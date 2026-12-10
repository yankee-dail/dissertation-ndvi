#!/usr/bin/env python3
"""
Крок 2b: частка кукурудзи й сої в кожній смузі граду за USDA Cropland Data Layer (30 м).

CDL береться з офіційного сервісу USDA NASS CropScape (без ключів):
    GetCDLFile?year=Y&bbox=x0,y0,x1,y1  (bbox у метрах EPSG:5070, CONUS Albers) -> URL готового GeoTIFF.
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

import numpy as np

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


def process(swath, year, args):
    import rasterio
    from rasterio.features import geometry_mask
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform
    tr = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
    poly = transform(tr, shape(swath["polygon"]))
    ring = poly.buffer(args.ring_km * 1000).difference(poly.buffer(args.gap_km * 1000))
    path = get_cdl(year, ring.bounds, args.cache)
    rec = {"id": swath["id"], "year": year, "area_km2": swath["area_km2"], "mesh_max_mm": swath["mesh_max_mm"]}
    if path is None:
        rec["error"] = "CDL недоступний"
        return rec
    with rasterio.open(path) as src:
        cdl = src.read(1)
        sw = ~geometry_mask([mapping(poly)], cdl.shape, src.transform)
        rg = ~geometry_mask([mapping(ring)], cdl.shape, src.transform)
    rec.update(fractions(cdl, sw, rg))
    if not args.keep:
        path.unlink(missing_ok=True)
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
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    done = {json.loads(l)["id"] for l in open(a.out)} if Path(a.out).exists() else set()
    todo = []
    for f in a.events:
        for l in open(f):
            d = json.loads(l)
            for s in d["swaths"]:
                if s["area_km2"] >= a.min_km2 and s["id"] not in done:
                    todo.append((s, int(d["day"][:4])))
    print(f"смуг до обробки: {len(todo)} (уже є {len(done)})", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex, open(a.out, "a") as fo:
        for i, rec in enumerate(ex.map(lambda x: process(x[0], x[1], a), todo), 1):
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f} с", flush=True)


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
