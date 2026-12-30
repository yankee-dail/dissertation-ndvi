#!/usr/bin/env python3
"""
Крок 2b: частка кукурудзи й сої в кожній смузі граду за USDA Cropland Data Layer (30 м).

CDL за рік береться ОДНИМ національним файлом USDA NASS (sites/default/files/Research_and_Science/Cropland/Release/datasets/<рік>_30m_cdls.zip, ~2 ГБ;
для 2024+ спершу 30 м, якщо немає - 10 м) і читається вікнами під кожну смугу (секунди на смугу).
Запасний режим --cropscape: запит на кожну смугу до сервісу CropScape (повільний, часто обривається).
Для кожної смуги з каталогу (events_*.jsonl) площею >= --min-km2 запитується CDL її року на охоплення
смуги + --ring-km і рахується:
    corn, soy        - частки кукурудзи (клас 1) і сої (клас 5) серед пікселів у смузі;
    crop             - corn + soy;
    ring_crop        - те саме в кільці від --gap-km до --ring-km навколо смуги (там будуть контрольні пікселі);
    n_px, ring_n_px  - кількість пікселів CDL.
Результат дописується в --out (jsonl, по рядку на смугу), тож перерваний запуск продовжується.
Файли CDL не зберігаються (кеш у --cache видаляється після обробки смуги, якщо не задано --keep).

    python scripts/cdl_filter.py --events data/hail_swath/events_2023.jsonl --out data/hail_swath/cdl_2023.jsonl
    python scripts/cdl_filter.py --selftest
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

SERVICE = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
CORN, SOY = 1, 5


def fractions(cdl, swath_mask, ring_mask):
    """cdl - 2-D класи CDL (0 - немає даних); маски - bool того ж розміру."""
    ok = cdl > 0
    out = {}
    for name, m in (("", swath_mask), ("ring_", ring_mask)):
        v = cdl[m & ok]
        n = int(v.size)
        out[f"{name}n_px"] = n
        out[f"{name}corn"] = float((v == CORN).mean()) if n else None
        out[f"{name}soy"] = float((v == SOY).mean()) if n else None
        out[f"{name}crop"] = float(np.isin(v, (CORN, SOY)).mean()) if n else None
    return out


UA = {"User-Agent": "Mozilla/5.0 (research download; dissertation-ndvi)"}


def get_national(year, workdir):
    """Завантажує і розпаковує національний CDL року; повертає шлях до .tif (з продовженням завантаження)."""
    import requests
    import zipfile
    wd = Path(workdir); wd.mkdir(parents=True, exist_ok=True)
    tifs = sorted(wd.glob(f"{year}_*cdls*/*.tif")) + sorted(wd.glob(f"{year}_*cdls*.tif"))
    if tifs:
        return tifs[0]
    for zp in sorted(wd.glob(f"{year}_*cdls*.zip")):   # архів, покладений вручну (завантажений у браузері)
        try:
            with zipfile.ZipFile(zp) as zz:
                members = [m for m in zz.namelist() if m.lower().endswith((".tif", ".tif.ovr", ".tfw", ".aux.xml"))]
                zz.extractall(wd / zp.stem, members)
        except zipfile.BadZipFile:
            continue   # недокачаний архів: далі - звичайне завантаження з продовженням
        tifs = sorted((wd / zp.stem).rglob("*.tif"))
        if tifs:
            return tifs[0]
    for name in (f"{year}_30m_cdls.zip", f"{year}_10m_cdls.zip"):
        z = wd / name
        url, total = None, 0
        for u in (f"https://www.nass.usda.gov/sites/default/files/Research_and_Science/Cropland/Release/datasets/{name}",
                  f"https://www.nass.usda.gov/Research_and_Science/Cropland/Release/datasets/{name}"):
            for k in range(6):  # 5xx у NASS буває тимчасовим: до 6 спроб з паузою
                try:  # HEAD сервер NASS інколи не віддає: пробуємо GET без читання тіла
                    with requests.get(u, stream=True, timeout=120, headers=UA) as r:
                        code = r.status_code
                        print(f"   {u}: HTTP {code}", flush=True)
                        if code == 200:
                            url, total = u, int(r.headers.get("Content-Length", 0))
                except Exception as e:  # noqa: BLE001
                    code = type(e).__name__
                    print(f"   {u}: {code}", flush=True)
                if url or code == 404:
                    break
                time.sleep(30 * (k + 1))
            if url:
                break
        if url is None:
            continue
        for attempt in range(20):
            have = z.stat().st_size if z.exists() else 0
            if total and have >= total:
                break
            try:
                hdr = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
                with requests.get(url, stream=True, timeout=120, headers=hdr) as r, open(z, "ab") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
                        have += len(chunk)
                print(f"   {name}: {have / 1e9:.2f} / {total / 1e9:.2f} ГБ", flush=True)
                if not total:
                    break
            except Exception as e:  # noqa: BLE001 - обрив з'єднання: продовжити з місця зупинки
                print(f"   {name}: {type(e).__name__}, продовжую", flush=True)
                time.sleep(15)
        with zipfile.ZipFile(z) as zz:
            members = [m for m in zz.namelist() if m.lower().endswith((".tif", ".tif.ovr", ".tfw", ".aux.xml"))]
            out = wd / z.stem
            zz.extractall(out, members)
        z.unlink()
        tifs = sorted(out.rglob("*.tif"))
        if tifs:
            return tifs[0]
    raise RuntimeError(f"національний CDL {year} недоступний")


def get_cdl(year, bounds5070, cache, attempts=5):
    import requests
    x0, y0, x1, y1 = (int(round(v)) for v in bounds5070)
    local = Path(cache) / f"cdl_{year}_{x0}_{y0}_{x1}_{y1}.tif"
    if local.exists() and local.stat().st_size > 0:
        return local
    for k in range(attempts):
        try:
            r = requests.get(SERVICE, params={"year": year, "bbox": f"{x0},{y0},{x1},{y1}"}, timeout=180)
            url = re.search(r"<returnURL>(.*?)</returnURL>", r.text)
            if r.status_code == 200 and url:
                t = requests.get(url.group(1), timeout=300)
                if t.status_code == 200 and t.content[:2] in (b"II", b"MM"):
                    local.parent.mkdir(parents=True, exist_ok=True)
                    local.write_bytes(t.content)
                    return local
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", 60)))
                continue
        except Exception as e:  # noqa: BLE001 - мережеві збої сервісу: повтор із паузою
            print(f"   CropScape: {type(e).__name__}", flush=True)
        time.sleep(10 * (k + 1))
    return None


def process(swath, year, args, national=None):
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform  # noqa: F401
    rec = {"id": swath["id"], "year": year, "area_km2": swath["area_km2"], "mesh_max_mm": swath["mesh_max_mm"]}
    if national is not None:
        src = national
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform
        poly = transform(tr, shape(swath["polygon"]))
        ring = poly.buffer(args.ring_km * 1000).difference(poly.buffer(args.gap_km * 1000))
        win = from_bounds(*ring.bounds, transform=src.transform).round_offsets().round_lengths()
        cdl = src.read(1, window=win, boundless=True, fill_value=0)
        wtr = src.window_transform(win)
    else:
        tr = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
        poly = transform(tr, shape(swath["polygon"]))
        ring = poly.buffer(args.ring_km * 1000).difference(poly.buffer(args.gap_km * 1000))
        path = get_cdl(year, ring.bounds, args.cache)
        if path is None:
            rec["error"] = "CDL недоступний"
            return rec
        with rasterio.open(path) as f:
            cdl, wtr = f.read(1), f.transform
        if not args.keep:
            path.unlink(missing_ok=True)
    sw = ~geometry_mask([mapping(poly)], cdl.shape, wtr)
    rg = ~geometry_mask([mapping(ring)], cdl.shape, wtr)
    rec.update(fractions(cdl, sw, rg))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--min-km2", type=float, default=50.0)
    ap.add_argument("--gap-km", type=float, default=3.0)
    ap.add_argument("--ring-km", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="/content/cdl_cache")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--cropscape", action="store_true", help="запит на кожну смугу до CropScape замість національного файлу")
    ap.add_argument("--national-dir", default="/content/cdl_national")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    done = set()
    if Path(a.out).exists():  # записи з помилкою не рахуються як готові
        done = {r["id"] for r in map(json.loads, open(a.out)) if "error" not in r}
    todo = {}
    for f in a.events:
        for l in open(f):
            d = json.loads(l)
            for s in d["swaths"]:
                if s["area_km2"] >= a.min_km2 and s["id"] not in done:
                    todo.setdefault(int(d["day"][:4]), []).append(s)
    print(f"смуг до обробки: {sum(map(len, todo.values()))} (уже є {len(done)})", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.out, "a") as fo:
        for year, swaths in sorted(todo.items()):
            if a.cropscape:
                with ThreadPoolExecutor(max_workers=a.workers) as ex:
                    recs = ex.map(lambda s: process(s, year, a), swaths)
                    for i, rec in enumerate(recs, 1):
                        fo.write(json.dumps(rec) + "\n"); fo.flush()
                continue
            import rasterio
            tif = get_national(year, a.national_dir)
            print(f"{year}: {tif.name}", flush=True)
            with rasterio.open(tif) as src:
                for i, s in enumerate(swaths, 1):
                    fo.write(json.dumps(process(s, year, a, national=src)) + "\n"); fo.flush()
                    if i % 200 == 0 or i == len(swaths):
                        print(f"  {year}: {i}/{len(swaths)}  {time.time() - t0:.0f} с", flush=True)
            if not a.keep:
                import shutil
                shutil.rmtree(tif.parent if tif.parent != Path(a.national_dir) else tif, ignore_errors=True)


def selftest():
    cdl = np.zeros((100, 100), np.uint8)
    cdl[:, :50] = CORN; cdl[:, 50:80] = SOY; cdl[:, 80:] = 176   # 176 - пасовище
    cdl[:10] = 0                                                 # немає даних
    sw = np.zeros_like(cdl, bool); sw[:, 40:60] = True
    rg = np.zeros_like(cdl, bool); rg[:, 80:] = True
    f = fractions(cdl, sw, rg)
    assert f["n_px"] == 90 * 20 and abs(f["corn"] - 0.5) < 1e-9 and abs(f["soy"] - 0.5) < 1e-9 and f["crop"] == 1.0, f
    assert f["ring_crop"] == 0.0, f
    print("selftest ok:", f)


if __name__ == "__main__":
    sys.exit(main())
