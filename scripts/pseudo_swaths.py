#!/usr/bin/env python3
"""
Псевдосмуги для перевірки порогу «на полях довкола смуги» там, де граду не було.

Кожну реальну смугу року (ті самі фільтри культур, що й для прогнозу) переносимо на 60, 90 або 120 км
у одному з 8 напрямків, з тією самою формою й датою. Перенесену смугу беремо, якщо:
  * жодна смуга MESH ≥ 25 мм за D−3 … D+3 не підходить до неї ближче ніж на --clear-km;
  * максимум MESH за D−3 … D+3 у смузі з запасом --clear-km менший за --mesh-max мм
    (добові максимуми MRMS, зведені максимумом до 0,05°: оцінка зверху);
  * кукурудза й соя за CDL того ж року займають ≥ --min-crop і в смузі, і в кільці 3–15 км.
Далі прогноз і оцінювання йдуть тим самим конвеєром, що й для справжніх смуг (каталог --out):
поріг рахується на кільці 5–10 км, а частка тривог міряється всередині псевдосмуги.

    python scripts/pseudo_swaths.py --years 2024 2025 --out data/hail_swath/pseudo
    python scripts/pseudo_swaths.py --selftest
"""
import argparse
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

POOL = 5                 # 0,01° → 0,05°
CONUS = (-129.99, 20.01, -60.01, 54.99)
BEARINGS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def pooled_day(day, cache):
    """Добовий максимум MESH (доба D: 12 UTC D … 12 UTC D+1), зведений максимумом до 0,05°; кеш у npz."""
    from mrms_swaths import fetch, read_mesh
    p = Path(cache) / f"pool_{day:%Y%m%d}.npz"
    if p.exists():
        z = np.load(p)
        return z["v"], z["lat"], z["lon"]
    f = fetch(day, cache)
    if f is None:
        return None
    v, lat, lon = read_mesh(f, CONUS)
    H, W = (v.shape[0] // POOL) * POOL, (v.shape[1] // POOL) * POOL
    v = v[:H, :W].reshape(H // POOL, POOL, W // POOL, POOL).max(axis=(1, 3))
    lat = lat[:H].reshape(-1, POOL).mean(1)
    lon = lon[:W].reshape(-1, POOL).mean(1)
    np.savez_compressed(p, v=v.astype(np.float32), lat=lat.astype(np.float32), lon=lon.astype(np.float32))
    try:
        f.unlink()   # повний файл більше не потрібен
    except OSError:
        pass
    return v, lat, lon


def box_max(v, lat, lon, bounds):
    w, s, e, n = bounds
    iy = np.flatnonzero((lat >= s) & (lat <= n)); ix = np.flatnonzero((lon >= w) & (lon <= e))
    if not len(iy) or not len(ix):
        return np.nan
    return float(v[np.ix_(iy, ix)].max())


def shift_poly(poly, dx_km, dy_km):
    from shapely.affinity import translate
    lat = poly.centroid.y
    return translate(poly, xoff=dx_km / (111.32 * np.cos(np.radians(lat))), yoff=dy_km / 110.57)


def candidates(sid, shifts):
    """Порядок спроб: зсуви за зростанням, напрямки з різного початку для різних смуг."""
    k = int(hashlib.md5(sid.encode()).hexdigest(), 16) % 8
    for r in shifts:
        for j in range(8):
            bx, by = BEARINGS[(k + j) % 8]
            n = np.hypot(bx, by)
            yield r, (k + j) % 8, r * bx / n, r * by / n


def selected(year, catalog, min_crop):
    crop = {r["id"]: r for r in map(json.loads, open(Path(catalog) / f"cdl_{year}.jsonl"))}
    days, sel = {}, []
    for line in open(Path(catalog) / f"events_{year}.jsonl"):
        d = json.loads(line)
        days.setdefault(d["day"], []).extend(sw["polygon"] for sw in d["swaths"])
        for sw in d["swaths"]:
            c = crop.get(sw["id"])
            if c and (c.get("crop") or 0) >= min_crop and (c.get("ring_crop") or 0) >= min_crop:
                sel.append(dict(sw, day=d["day"]))
    return sel, days


def main_run(a):
    import rasterio
    from shapely.geometry import shape, mapping
    from cdl_filter import get_national, process
    out = Path(a.out); (out / "rasters").mkdir(parents=True, exist_ok=True)
    Path(a.mrms_cache).mkdir(parents=True, exist_ok=True)
    for y in a.years:
        sel, by_day = selected(y, a.catalog, a.min_crop)
        ev_path, cdl_path = out / f"events_{y}.jsonl", out / f"cdl_{y}.jsonl"
        done = {json.loads(l)["orig_id"] for l in open(ev_path)} if ev_path.exists() else set()
        tried_path = out / f"tried_{y}.jsonl"
        tried = {json.loads(l)["orig_id"] for l in open(tried_path)} if tried_path.exists() else set()
        national = rasterio.open(get_national(y, a.cdl_dir))
        cargs = argparse.Namespace(ring_km=15.0, gap_km=3.0)
        n_ok = 0
        print(f"{y}: смуг {len(sel)}, готово раніше {len(done)}", flush=True)
        for s in sel:
            if s["id"] in done or s["id"] in tried:
                continue
            D = date.fromisoformat(s["day"])
            win = [D + timedelta(days=k) for k in range(-3, 4)]
            pooled = [pooled_day(d, a.mrms_cache) for d in win]
            if sum(p is not None for p in pooled) < 6:
                open(tried_path, "a").write(json.dumps({"orig_id": s["id"], "skip": "немає даних MRMS"}) + "\n")
                continue
            hail = [shape(p) for d in win for p in by_day.get(str(d), [])]
            poly0 = shape(s["polygon"])
            found = None
            for r, b, dx, dy in candidates(s["id"], a.shifts):
                poly = shift_poly(poly0, dx, dy)
                big = poly.buffer(a.clear_km / 100.0)
                w, so, e, n = big.bounds
                if w < CONUS[0] or e > CONUS[2] or so < CONUS[1] or n > CONUS[3]:
                    continue
                if any(big.intersects(h) for h in hail):
                    continue
                mx = max(box_max(*p, big.bounds) for p in pooled if p is not None)
                if not np.isfinite(mx) or mx >= a.mesh_max:
                    continue
                c = process({"id": "P" + s["id"], "polygon": mapping(poly), "area_km2": s["area_km2"],
                             "mesh_max_mm": 0.0}, y, cargs, national)
                if (c.get("crop") or 0) < a.min_crop or (c.get("ring_crop") or 0) < a.min_crop:
                    continue
                found = (r, b, poly, c, big)
                break
            if found is None:
                open(tried_path, "a").write(json.dumps({"orig_id": s["id"], "skip": "немає місця без граду"}) + "\n")
                continue
            r, b, poly, c, big = found
            pid = "P" + s["id"]
            # растри MESH для прогнозу: доба D і максимум за D−3 … D+3 у вікні ±0,6° навколо псевдосмуги
            w, so, e, n = poly.buffer(0.6).bounds
            day_v, lat, lon = pooled[3] if pooled[3] is not None else next(p for p in pooled if p is not None)
            iy = np.flatnonzero((lat >= so) & (lat <= n)); ix = np.flatnonzero((lon >= w) & (lon <= e))
            sub = lambda v: v[np.ix_(iy, ix)]
            mesh = sub(day_v) if pooled[3] is not None else np.zeros((len(iy), len(ix)), np.float32)
            wmax = np.max([sub(p[0]) for p in pooled if p is not None], axis=0)
            np.savez_compressed(out / "rasters" / f"{pid}.npz", mesh=mesh, mesh_window_max=wmax,
                                lat=lat[iy], lon=lon[ix])
            rec = {"day": s["day"], "orig_id": s["id"], "swaths": [
                {"id": pid, "polygon": mapping(poly), "area_km2": s["area_km2"],
                 "mesh_max_mm": float(sub(day_v).max()) if pooled[3] is not None else 0.0,
                 "orig_mesh_max_mm": s["mesh_max_mm"], "shift_km": r, "bearing": b}]}
            open(ev_path, "a").write(json.dumps(rec) + "\n")
            open(cdl_path, "a").write(json.dumps(dict(c, id=pid, orig_id=s["id"])) + "\n")
            n_ok += 1
            if n_ok % 25 == 0:
                print(f"   {y}: псевдосмуг {n_ok}", flush=True)
        print(f"{y}: нових псевдосмуг {n_ok}", flush=True)


def selftest():
    from shapely.geometry import box
    p = box(-95, 42, -94.8, 42.1)
    q = shift_poly(p, 90, 0)
    dx_km = (q.centroid.x - p.centroid.x) * 111.32 * np.cos(np.radians(42.05))
    assert abs(dx_km - 90) < 0.5, dx_km
    c = list(candidates("20240502_002", [60, 90]))
    assert len(c) == 16 and c[0][0] == 60 and abs(np.hypot(c[0][2], c[0][3]) - 60) < 1e-6
    v = np.zeros((10, 10), np.float32); v[2, 3] = 40
    lat = np.linspace(45, 44.55, 10); lon = np.linspace(-95, -94.55, 10)
    assert box_max(v, lat, lon, (-95, 44.8, -94.8, 45)) == 40 and box_max(v, lat, lon, (-94.7, 44.5, -94.5, 44.7)) == 0
    print("selftest ok: shift 90 km →", round(dx_km, 2), "km; 16 candidates; box max")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--catalog", default="data/hail_swath")
    ap.add_argument("--out", default="data/hail_swath/pseudo")
    ap.add_argument("--shifts", type=float, nargs="+", default=[60, 90, 120])
    ap.add_argument("--clear-km", type=float, default=15.0)
    ap.add_argument("--mesh-max", type=float, default=10.0)
    ap.add_argument("--min-crop", type=float, default=0.3)
    ap.add_argument("--mrms-cache", default="/content/mrms_cache")
    ap.add_argument("--cdl-dir", default="/content/cdl_national")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    main_run(a)


if __name__ == "__main__":
    sys.exit(main())
