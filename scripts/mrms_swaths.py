#!/usr/bin/env python3
"""
Крок 2: каталог смуг граду з радарного продукту NOAA MRMS MESH (Maximum Estimated Size of Hail).

Для кожної доби D сезону береться добовий максимум MESH_Max_1440min на 12:00 UTC доби D+1
(охоплює конвективну добу 12 UTC D … 12 UTC D+1). У межах регіону:
  1. маска MESH >= --mesh-mm (типово 25 мм, «шкідливий град»);
  2. зв'язні області (8-зв'язність) після закриття розривів до --close-px пікселів;
  3. смуга - область площею >= --min-km2; для неї: площа, максимальний і медіанний MESH,
     площі за бінами MESH (25–40, 40–60, >60 мм), центр, охоплення, довжина й ширина
     (головні осі розподілу пікселів), полігон (WGS84, GeoJSON);
  4. для контролю зберігається маленький растр навколо смуги (+--pad-km): MESH доби D і
     максимум MESH за D−3 … D+3. Контроль - пікселі, де цей максимум = 0 і які далі за --buffer-km
     від смуги (вирішується в hail_swath_eval.py, тут лише растри).
  5. --spc: точкові звіти SPC про град тієї доби в охопленні смуги (для порівняння «точка проти смуги»).

Сітка MRMS: 0,01°, широти 55,0 → 20,0 (спадають), довготи 230,0 → 300,0 (схід, 0–360).
Мережа: архів NOAA на AWS (без ключів). Файли кешуються в --cache.

    python scripts/mrms_swaths.py --years 2022 2023 2024 2025 --months 5 8 \
        --bbox -104 37 -89 49 --out data/hail_swath/events_us.jsonl --rasters data/hail_swath/rasters
    python scripts/mrms_swaths.py --selftest
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

S3 = "https://noaa-mrms-pds.s3.amazonaws.com"
PRODUCT = "CONUS/MESH_Max_1440min_00.50"
BINS_MM = ((25, 40), (40, 60), (60, 1e9))
DEG = 0.01


# ---------- геометрія смуг (без мережі; перевіряється --selftest) ----------

def pixel_km2(lat):
    """Площа пікселя 0,01° × 0,01° на широті lat, км²."""
    return (DEG * 111.32) * (DEG * 111.32 * math.cos(math.radians(lat)))


def find_swaths(mesh, lat, lon, mesh_mm=25.0, min_km2=20.0, close_px=2):
    """mesh - 2-D (lat × lon) у мм, lat і lon - 1-D центри. Повертає список словників-смуг."""
    from scipy import ndimage
    hit = mesh >= mesh_mm
    if close_px > 0:
        st = np.ones((2 * close_px + 1,) * 2, bool)
        closed = ndimage.binary_closing(hit, structure=st) | hit
    else:
        closed = hit
    lab, n = ndimage.label(closed, structure=np.ones((3, 3), bool))
    out = []
    LAT = np.broadcast_to(lat[:, None], mesh.shape)
    LON = np.broadcast_to(lon[None, :], mesh.shape)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = (lab[sl] == i) & hit[sl]  # площа - лише справжні пікселі >= порогу, без закритих розривів
        if not m.any():
            continue
        la, lo, v = LAT[sl][m], LON[sl][m], mesh[sl][m]
        area = float(sum(pixel_km2(x) for x in la))
        if area < min_km2:
            continue
        # головні осі: координати в км відносно центру
        y = (la - la.mean()) * 111.32
        x = (lo - lo.mean()) * 111.32 * math.cos(math.radians(la.mean()))
        if len(x) > 2:
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([x, y]))))[::-1]
            length, width = 4 * math.sqrt(max(ev[0], 0)), 4 * math.sqrt(max(ev[1], 0))
        else:
            length = width = 0.0
        bins = {f"{int(a)}-{int(b) if b < 1e8 else 'inf'}": float(sum(pixel_km2(q) for q in la[(v >= a) & (v < b)]))
                for a, b in BINS_MM}
        out.append({"area_km2": round(area, 1), "mesh_max_mm": float(v.max()), "mesh_median_mm": float(np.median(v)),
                    "area_by_mesh_km2": {k: round(b, 1) for k, b in bins.items()},
                    "centroid": [float(lo.mean()), float(la.mean())],
                    "bbox": [float(lo.min()), float(la.min()), float(lo.max()), float(la.max())],
                    "length_km": round(length, 1), "width_km": round(width, 1),
                    "_label": i, "_slice": sl})
    return out, lab


def swath_polygon(lab, label, sl, lat, lon):
    """Полігон смуги (WGS84) з растру міток."""
    import rasterio.features
    from rasterio.transform import from_origin
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    sub = (lab[sl] == label).astype(np.uint8)
    la0, lo0 = lat[sl[0]], lon[sl[1]]
    tr = from_origin(lo0[0] - DEG / 2, la0[0] + DEG / 2, DEG, DEG)  # широти спадають
    geoms = [shape(g) for g, v in rasterio.features.shapes(sub, mask=sub.astype(bool), transform=tr) if v == 1]
    return mapping(unary_union(geoms).simplify(DEG / 2))


# ---------- читання MRMS ----------

def fetch(day, cache):
    """Файл добового максимуму на 12:00 UTC доби day+1 (найближчий до 12:00 у межах ±30 хв)."""
    import requests
    import xml.etree.ElementTree as ET
    nxt = day + timedelta(days=1)
    stamp = nxt.strftime("%Y%m%d")
    local = Path(cache) / f"MESH1440_{stamp}_12.grib2"
    if local.exists() and local.stat().st_size > 0:
        return local
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    r = requests.get(S3 + "/", params={"list-type": "2", "prefix": f"{PRODUCT}/{stamp}/"}, timeout=60)
    keys = [k.find("s3:Key", ns).text for k in ET.fromstring(r.content).findall("s3:Contents", ns)]
    best, bestd = None, 1e9
    for k in keys:
        # ключ: .../MRMS_MESH_Max_1440min_00.50_YYYYMMDD-HHMMSS.grib2.gz
        mt = re.search(r"_(\d{8})-(\d{2})(\d{2})\d{2}\.grib2", k)
        if not mt or mt.group(1) != stamp:
            continue
        d = abs(int(mt.group(2)) * 60 + int(mt.group(3)) - 720)
        if d < bestd:
            best, bestd = k, d
    if best is None or bestd > 30:
        return None
    for attempt in range(4):
        rr = requests.get(f"{S3}/{best}", timeout=120)
        if rr.status_code == 200:
            break
        time.sleep(10 * (attempt + 1))
    else:
        return None
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(gzip.decompress(rr.content))
    return local


def read_mesh(path, bbox):
    import xarray as xr
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    a = ds[list(ds.data_vars)[0]]
    lat = a.latitude.values
    lon = np.where(a.longitude.values > 180, a.longitude.values - 360, a.longitude.values)
    w, s, e, n = bbox
    iy, ix = np.flatnonzero((lat >= s) & (lat <= n)), np.flatnonzero((lon >= w) & (lon <= e))
    v = a.values[np.ix_(iy, ix)].astype(np.float32)
    v[~np.isfinite(v) | (v < 0)] = 0
    return v, lat[iy], lon[ix]


def spc_reports(year, cache, months=(5, 8)):
    """Точкові звіти SPC про град за рік: дата, час (CST), координати, розмір у дюймах.
    Спершу річний файл WCM (є з затримкою ~1 рік); якщо року в ньому немає - добові файли
    climo/reports/YYMMDD_rpts_filtered_hail.csv за сезон (розмір у сотих дюйма, час HHMM CST)."""
    import csv
    import io
    import zipfile
    import requests
    Path(cache).mkdir(parents=True, exist_ok=True)
    p = Path(cache) / f"spc_hail_{year}.csv"
    if not p.exists():
        rows = []
        for name in (f"1955-{year}_hail.csv.zip", f"1955-{year + 1}_hail.csv.zip", f"1955-{year + 2}_hail.csv.zip"):
            r = requests.get(f"https://www.spc.noaa.gov/wcm/data/{name}", timeout=180)
            if r.status_code != 200:
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0]).decode("latin-1")
            rows = [{"date": f"{x['yr']}-{int(x['mo']):02d}-{int(x['dy']):02d}", "time": x.get("time", "0"),
                     "lat": x["slat"], "lon": x["slon"], "size_in": x["mag"]}
                    for x in csv.DictReader(io.StringIO(raw)) if x.get("yr") == str(year)]
            if rows:
                break
        if not rows:  # року ще немає в річному файлі: добові звіти (уже в межах конвективної доби 12–12 UTC)
            d = date(year, months[0], 1)
            while d.month <= months[1] and d.year == year:
                r = requests.get(f"https://www.spc.noaa.gov/climo/reports/{d.strftime('%y%m%d')}_rpts_filtered_hail.csv",
                                 timeout=60)
                if r.status_code == 200:
                    for x in csv.DictReader(io.StringIO(r.text)):
                        try:
                            t = int(x["Time"])
                        except (KeyError, ValueError):
                            continue
                        # звіт після півночі CST належить конвективній добі d, але календарно - d+1
                        cal = d + timedelta(days=1) if t < 600 else d
                        rows.append({"date": cal.isoformat(), "time": f"{t:04d}", "lat": x["Lat"], "lon": x["Lon"],
                                     "size_in": float(x["Size"]) / 100})
                d += timedelta(days=1)
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["date", "time", "lat", "lon", "size_in"])
            wr.writeheader(); wr.writerows(rows)
        print(f"SPC {year}: звітів {len(rows)}", flush=True)
    with open(p) as f:
        return [{"date": x["date"], "time": x["time"], "lat": float(x["lat"]), "lon": float(x["lon"]),
                 "size_in": float(x["size_in"])} for x in csv.DictReader(f)]


def _hhmm(t):
    """'14:35:00' або '1435' -> 1435."""
    t = str(t or "0").replace(":", "")
    return int(t[:4]) if t[:4].isdigit() else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+")
    ap.add_argument("--months", type=int, nargs=2, default=[5, 8])
    ap.add_argument("--bbox", type=float, nargs=4, default=[-104.0, 37.0, -89.0, 49.0])
    ap.add_argument("--mesh-mm", type=float, default=25.0)
    ap.add_argument("--min-km2", type=float, default=20.0)
    ap.add_argument("--close-px", type=int, default=2)
    ap.add_argument("--pad-km", type=float, default=25.0)
    ap.add_argument("--window-days", type=int, default=3)
    ap.add_argument("--spc", action="store_true")
    ap.add_argument("--cache", default="data/hail_swath/mrms_cache")
    ap.add_argument("--rasters", default="data/hail_swath/rasters")
    ap.add_argument("--out", default="data/hail_swath/events_us.jsonl")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["day"] for l in open(a.out)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.rasters).mkdir(parents=True, exist_ok=True)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    grids = {}

    def grid(d):
        if d not in grids:
            f = fetch(d, a.cache)
            grids[d] = read_mesh(f, a.bbox) if f else None
        return grids[d]

    for y in a.years:
        spc = spc_reports(y, a.cache, tuple(a.months)) if a.spc else []
        d = date(y, a.months[0], 1)
        end = date(y, a.months[1] + 1, 1) - timedelta(days=1) if a.months[1] < 12 else date(y, 12, 31)
        while d <= end:
            if d.isoformat() in done:
                d += timedelta(days=1); continue
            g = grid(d)
            rec_day = {"day": d.isoformat(), "swaths": []}
            if g is not None:
                v, lat, lon = g
                sw, lab = find_swaths(v, lat, lon, a.mesh_mm, a.min_km2, a.close_px)
                if sw:
                    wins = [grid(d + timedelta(days=k)) for k in range(-a.window_days, a.window_days + 1)]
                    wmax = np.max([w[0] for w in wins if w is not None], axis=0)
                for j, s in enumerate(sw):
                    sl = s.pop("_slice"); lb = s.pop("_label")
                    s["id"] = f"{d.strftime('%Y%m%d')}_{j:03d}"
                    s["polygon"] = swath_polygon(lab, lb, sl, lat, lon)
                    pad = int(round(a.pad_km / 1.0))  # ≈1 км на піксель
                    r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, len(lat))
                    c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, len(lon))
                    np.savez_compressed(Path(a.rasters) / f"{s['id']}.npz", mesh=v[r0:r1, c0:c1],
                                        mesh_window_max=wmax[r0:r1, c0:c1], swath=(lab[r0:r1, c0:c1] == lb),
                                        lat=lat[r0:r1], lon=lon[c0:c1])
                    if spc:
                        x0, y0, x1, y1 = s["bbox"]
                        # SPC: час у CST; конвективна доба MESH (12 UTC D … 12 UTC D+1) = 06:00 CST D … 06:00 CST D+1
                        nd_ = (d + timedelta(days=1)).isoformat()
                        in_day = lambda r: (r["date"] == d.isoformat() and _hhmm(r["time"]) >= 600) or \
                            (r["date"] == nd_ and _hhmm(r["time"]) < 600)
                        s["spc_reports"] = [r for r in spc if in_day(r)
                                            and x0 - 0.05 <= r["lon"] <= x1 + 0.05 and y0 - 0.05 <= r["lat"] <= y1 + 0.05]
                    rec_day["swaths"].append(s)
            else:
                rec_day["missing"] = True
            with open(a.out, "a") as f:
                f.write(json.dumps(rec_day) + "\n")
            print(f"{d}: смуг {len(rec_day['swaths'])}" + (" (немає файлу)" if g is None else ""), flush=True)
            for k in [k for k in grids if k < d - timedelta(days=a.window_days)]:
                del grids[k]
            d += timedelta(days=1)


def selftest():
    """Синтетична сітка: еліптична смуга 60 × 6 км з розривом у 1 піксель і дрібна пляма 3 км²."""
    lat = np.arange(43.5, 42.0, -DEG)
    lon = np.arange(-95.0, -93.0, DEG)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    y = (LA - 42.75) * 111.32
    x = (LO + 94.0) * 111.32 * math.cos(math.radians(42.75))
    u, v = (x + y) / math.sqrt(2), (y - x) / math.sqrt(2)   # смуга під 45°
    mesh = np.where((u / 30) ** 2 + (v / 3) ** 2 <= 1, 45.0, 0.0)
    mesh[np.abs(u) < 0.6] = 0              # розрив поперек смуги
    mesh[(np.abs(x - 50) < 1) & (np.abs(y - 40) < 1.5)] = 30.0  # мала пляма
    sw, lab = find_swaths(mesh, lat, lon, 25, 20, 2)
    assert len(sw) == 1, f"очікувалась 1 смуга, знайдено {len(sw)}"
    s = sw[0]
    assert 52 <= s["length_km"] <= 68 and 4 <= s["width_km"] <= 8, s
    true_area = float((mesh == 45).sum() * pixel_km2(42.75))
    assert abs(s["area_km2"] - true_area) / true_area < 0.02, (s["area_km2"], true_area)
    print("selftest ok:", {k: s[k] for k in ("area_km2", "length_km", "width_km", "mesh_max_mm")})


if __name__ == "__main__":
    sys.exit(main())
