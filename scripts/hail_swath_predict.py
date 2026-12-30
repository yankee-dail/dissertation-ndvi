#!/usr/bin/env python3
"""
Кроки 4–5: причинний прогноз і оцінки детектора для кожної смуги граду та для калібрувальних зон.

Режим --mode events (тест, смуги 2024–2025 з кукурудзою й соєю >= --min-crop у смузі й кільці):
  1. фрагменти 2,56 км регулярної сітки UTM, центри яких лежать у смузі, розширеній на --ring-km
     (не більше --max-patches: усі фрагменти смуги до половини ліміту, решта - випадкові з кільця);
  2. Sentinel-2 L2A за [D − --pre-days, D + --post-days]; ціль - перша дата після граду (≥ D+1; знімок доби D
     не береться ні як ціль, ні як опорний), де
     хмарність фрагментів ≤ --target-max-cloud; опорне значення - останній чистий знімок до цілі
     (як у hail_validation.py, лінивим читанням дат);
  3. для кожного запуску моделі (насіння) - μ (крок 2), σ (σ-модель) і оцінки ndvi, ndre, ms та dndvi
     (dndvi - різниця NDVI опорного знімка й цілі, без моделі) на 20 м;
  4. оцінки усереднюються блоками --pool×--pool (типово 4 → 80 м; лише за вегетуючими чистими
     пікселями, блок валідний, якщо їх ≥ 50 %) і складаються в одну сітку події;
  5. до сітки додаються: MESH доби граду й максимум за ±3 доби (з растрів каталогу), знакова відстань
     до межі смуги, км (від'ємна всередині), клас CDL (переважний у блоці), рядки/стовпці звітів SPC,
     давність опорного знімка, наявність Sentinel-1 між опорним знімком і ціллю, місяць, доби після граду.
  Результат: <out>/<id>.npz у форматі hail_swath_eval.py + рядок у <out>/per_event.jsonl.

Режим --mode calib (зони 2023 без граду): ті самі оцінки, пули і ключі груп (давність, S1, місяць) для
  випадкових цілей травня–серпня (--samples-per-patch на фрагмент) → <out>/calib.npz.

Потрібні: моделі results/hail_swath/models/{step2,unc}_causal_seed*/model.pt; дані зон на Drive;
  національний CDL року (скачується один раз, як у cdl_filter.py). Мережа: Earth Search, Planetary
  Computer (STAC Sentinel-1 - лише перелік сцен), USDA.

    python scripts/hail_swath_predict.py --mode calib --zones-root $DATA --out $DATA/pred
    python scripts/hail_swath_predict.py --mode events --years 2024 2025 --out $DATA/pred --shard 0 --n-shards 1
"""
import argparse
import json
import math
import re
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))

PATCH_M, RES = 2560, 20
PX = PATCH_M // RES
DETS = ("ndvi", "ndre", "ms", "dndvi", "dndre")   # dndre - різниця NDRE опорного знімка й цілі, без моделі
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


# ---------- допоміжне без мережі (перевіряється --selftest) ----------

def pool_mean(a, valid, k):
    """Середнє блоками k×k за валідними пікселями; NaN, якщо валідних < половини блоку."""
    H, W = a.shape
    a = a[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k)
    v = valid[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k)
    n = v.sum(axis=(1, 3))
    s = np.where(v, a, 0).sum(axis=(1, 3))
    out = np.where(n >= k * k / 2, s / np.maximum(n, 1), np.nan)
    return out.astype(np.float32)


def pool_mode(a, k):
    H, W = a.shape
    b = a[:H - H % k, :W - W % k].reshape(H // k, k, W // k, k).transpose(0, 2, 1, 3).reshape(H // k, W // k, k * k)
    out = np.zeros(b.shape[:2], a.dtype)
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            vals, cnt = np.unique(b[i, j], return_counts=True)
            out[i, j] = vals[np.argmax(cnt)]
    return out


def choose_cells(poly_utm, ring_m, max_patches, seed=0):
    """Клітинки 2,56 км (лівий нижній кут), центри яких у смузі + ring_m; смуга - пріоритет."""
    from shapely.geometry import Point
    big = poly_utm.buffer(ring_m)
    x0, y0, x1, y1 = big.bounds
    xs = np.arange(math.floor(x0 / PATCH_M) * PATCH_M, x1, PATCH_M)
    ys = np.arange(math.floor(y0 / PATCH_M) * PATCH_M, y1, PATCH_M)
    inside, ring = [], []
    for x in xs:
        for y in ys:
            c = Point(x + PATCH_M / 2, y + PATCH_M / 2)
            if poly_utm.buffer(PATCH_M / 2).contains(c):
                inside.append((float(x), float(y)))
            elif big.contains(c):
                ring.append((float(x), float(y)))
    rng = np.random.default_rng(seed)
    n_in = min(len(inside), max_patches // 2)
    sel_in = [inside[i] for i in sorted(rng.choice(len(inside), n_in, replace=False))] if n_in else []
    n_ring = min(len(ring), max_patches - n_in)
    sel_ring = [ring[i] for i in sorted(rng.choice(len(ring), n_ring, replace=False))] if n_ring else []
    return sel_in + sel_ring


def mosaic(cells, tiles, k):
    """Склеює пули фрагментів (кожен PX/k × PX/k) у сітку; повертає (масив, x0, y_top, крок_м)."""
    step = PATCH_M // (PX // k)
    xs = sorted({c[0] for c in cells}); ys = sorted({c[1] for c in cells})
    x0, y0, x1, y1 = xs[0], ys[0], xs[-1] + PATCH_M, ys[-1] + PATCH_M
    n = PX // k
    W, H = int((x1 - x0) / step), int((y1 - y0) / step)
    shape = tiles[0].shape[:-2]
    out = np.full(shape + (H, W), np.nan, np.float32)
    for (x, y), t in zip(cells, tiles):
        c = int((x - x0) / step); r = int((y1 - (y + PATCH_M)) / step)
        out[..., r:r + n, c:c + n] = t
    return out, x0, y1, step


def signed_dist_km(poly_utm, X, Y):
    """Знакова відстань (км) від центрів пікселів до межі смуги; від'ємна всередині."""
    import shapely
    pts = shapely.points(X.ravel(), Y.ravel())
    d = shapely.distance(poly_utm.boundary, pts) / 1000.0
    ins = shapely.contains(poly_utm, pts)
    return np.where(ins, -d, d).reshape(X.shape).astype(np.float32)


def selftest():
    a = np.arange(16, dtype=float).reshape(4, 4); v = np.ones_like(a, bool); v[0, 0] = False
    p = pool_mean(a, v, 2)
    assert p.shape == (2, 2) and abs(p[0, 0] - (1 + 4 + 5) / 3) < 1e-6, p
    v2 = np.zeros_like(a, bool); v2[0, 0] = True
    assert np.isnan(pool_mean(a, v2, 2)[0, 0])
    m = pool_mode(np.array([[1, 1, 5, 5], [1, 5, 5, 5], [0, 0, 1, 1], [0, 3, 1, 1]], np.uint8), 2)
    assert m.tolist() == [[1, 5], [0, 1]], m
    from shapely.geometry import box
    poly = box(10000, 10000, 20000, 13000)
    cells = choose_cells(poly, 5000, 40)
    assert 0 < len(cells) <= 40
    t = [np.full((1, PX // 4, PX // 4), i, np.float32) for i in range(len(cells))]
    mo, x0, ytop, step = mosaic(cells, t, 4)
    assert step == 80 and np.isfinite(mo).sum() == len(cells) * (PX // 4) ** 2
    X, Y = np.meshgrid([15000.0, 25000.0], [11500.0])
    d = signed_dist_km(poly, X, Y)
    assert d[0, 0] < 0 and abs(d[0, 0] + 1.5) < 1e-6 and abs(d[0, 1] - 5.0) < 1e-6, d
    print("selftest ok: pool, mode, cells", len(cells), "mosaic", mo.shape, "dist", d.round(2).tolist())


# ---------- мережа й моделі ----------

def s1_available(bbox_ll, d0, d1, cache):
    """Чи є сцена Sentinel-1 RTC (Planetary Computer) у (d0, d1] над охопленням. Лише перелік, без даних."""
    key = (tuple(round(v, 3) for v in bbox_ll), str(d0), str(d1))
    if key in cache:
        return cache[key]
    body = {"collections": ["sentinel-1-rtc"], "bbox": list(bbox_ll),
            "datetime": f"{d0 + timedelta(days=1)}T00:00:00Z/{d1}T23:59:59Z", "limit": 1}
    for k in range(4):
        try:
            r = requests.post(PC_STAC, json=body, timeout=60)
            if r.status_code == 200:
                cache[key] = int(len(r.json().get("features", [])) > 0)
                return cache[key]
        except requests.RequestException:
            pass
        time.sleep(10 * (k + 1))
    cache[key] = -1  # невідомо
    return -1


def model_scores(models, ds, i):
    """Повертає {det: (n_seeds, H, W)}, valid (H, W), дати цілі й опорного знімка (ordinal-дні)."""
    from validation_extras import predict
    from anomaly_detection import scores, nd, VEG_NDVI, B8, B4, B8A, B5
    from eval_protocol import CLEAN_PIXEL_THRESH
    out = {d: [] for d in DETS}
    valid = None
    for s2, un in models:
        y_ref, t, tc, mu, _, sigma = predict(s2, un, ds, ds, i, "cpu")
        sc = scores(t, mu, sigma)
        sc["dndvi"] = nd(y_ref, B8, B4) - nd(t, B8, B4)
        sc["dndre"] = nd(y_ref, B8A, B5) - nd(t, B8A, B5)
        v = (tc < CLEAN_PIXEL_THRESH) & (nd(y_ref, B8, B4) > VEG_NDVI)
        valid = v if valid is None else valid & v
        for d in DETS:
            out[d].append(sc[d])
    p = ds.pick(i)
    return {d: np.stack(v) for d, v in out.items()}, valid, int(p["t_days"][p["target_idx"]]), int(p["t_days"][p["ref_idx"]])


def load_models(model_dir, seeds):
    import torch
    from model import ResidualUNet, ResidualUNetUncertainty
    from sen12mscrts_dataset import n_bands, n_input_channels
    ms = []
    for s in seeds:
        a = ResidualUNet(n_input_channels(), n_bands())
        a.load_state_dict(torch.load(Path(model_dir) / f"step2_causal_seed{s}" / "model.pt", map_location="cpu"))
        b = ResidualUNetUncertainty(n_input_channels(), n_bands())
        b.load_state_dict(torch.load(Path(model_dir) / f"unc_causal_seed{s}" / "model.pt", map_location="cpu"))
        ms.append((a.eval(), b.eval()))
    return ms


def day_to_date(t_day):
    from sen12mscrts_dataset import SEN12MSCRTSPatchDataset
    return SEN12MSCRTSPatchDataset._day_to_date(t_day)


# ---------- калібрування ----------

def run_calib(a, models):
    from train_step2 import build_dataset
    from pyproj import Transformer
    rows = [r for r in json.load(open(a.plan)) if r["role"] == "calib"]
    acc = {f"score_{d}": [] for d in DETS}
    acc.update(ref_age_days=[], s1=[], month=[], zone=[])
    s1_cache = {}
    for r in rows:
        man = json.load(open(Path(a.zones_root) / r["region"] / "manifest.json"))
        bb = r["zone"]["calib"]["bbox"]
        ds = build_dataset(a.zones_root, [f"{r['region']}/zones/calib"], PX, "random_clean", 0.3, 0,
                           near_mode="prior", samples_per_patch=a.samples_per_patch, ref_select="latest_clean")
        for i in range(len(ds)):
            sc, valid, td, rd = model_scores(models, ds, i)
            tdate, rdate = day_to_date(td), day_to_date(rd)
            if not (5 <= tdate.month <= 8) or not valid.any():
                continue
            s1 = s1_available(bb, rdate, tdate, s1_cache)
            for d in DETS:
                pooled = np.stack([pool_mean(x, valid, a.pool) for x in sc[d]])  # (seeds, h, w)
                acc[f"score_{d}"].append(pooled.reshape(len(models), -1))
            n = acc["score_ndvi"][-1].shape[1]
            acc["ref_age_days"].append(np.full(n, (tdate - rdate).days, np.int16))
            acc["s1"].append(np.full(n, s1, np.int8)); acc["month"].append(np.full(n, tdate.month, np.int8))
            acc["zone"].append(np.full(n, rows.index(r), np.int8))
        print(f"калібрування {r['region']}: зразків {sum(x.shape[1] for x in acc['score_ndvi'])}", flush=True)
    out = {k: (np.concatenate(v, axis=1) if k.startswith("score_") else np.concatenate(v)) for k, v in acc.items()}
    ok = np.isfinite(out["score_ndvi"]).all(axis=0)
    out = {k: (v[:, ok] if k.startswith("score_") else v[ok]) for k, v in out.items()}
    out["zones"] = np.array([r["region"] for r in rows])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / "calib.npz", **out)
    print(f"збережено {Path(a.out) / 'calib.npz'}: {ok.sum()} пулів по {len(models)} моделях", flush=True)


# ---------- події ----------

def selected_swaths(a):
    sel = []
    for y in a.years:
        crop = {r["id"]: r for r in map(json.loads, open(Path(a.catalog) / f"cdl_{y}.jsonl"))}
        for line in open(Path(a.catalog) / f"events_{y}.jsonl"):
            d = json.loads(line)
            for s in d["swaths"]:
                c = crop.get(s["id"])
                if c and (c.get("crop") or 0) >= a.min_crop and (c.get("ring_crop") or 0) >= a.min_crop:
                    s["day"] = d["day"]; s["crop"] = c["crop"]
                    sel.append(s)
    return sel


def run_events(a, models):
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import shape, box
    from shapely.ops import transform as sh_transform
    from rasterio.enums import Resampling
    from sen12mscrts_dataset import SEN12MSCRTSPatchDataset
    from fetch_s2_l2a import BAND_ASSETS, CLOUDY_SCL, baseline, read_asset, write_date
    from hail_validation import stac_items
    from cdl_filter import get_national

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = out / "per_event.jsonl"
    done = {json.loads(l)["id"] for l in log.read_text().splitlines()} if log.exists() else set()
    swaths = selected_swaths(a)[a.shard::a.n_shards]
    if a.max_events:
        swaths = swaths[:a.max_events]
    print(f"смуг для прогнозу: {len(swaths)} (готово раніше {len(done & {s['id'] for s in swaths})})", flush=True)
    cdl_src, s1_cache = {}, {}
    for s in swaths:
        if s["id"] in done:
            continue
        D = date.fromisoformat(s["day"])
        rec = {"id": s["id"], "day": s["day"], "area_km2": s["area_km2"], "mesh_max_mm": s["mesh_max_mm"]}
        poly_ll = shape(s["polygon"])
        lon, lat = poly_ll.centroid.x, poly_ll.centroid.y
        items = stac_items(lon, lat, D - timedelta(days=a.pre_days), D + timedelta(days=a.post_days), a.collection)
        items = [i for i in items if all(i["assets"].get(x, {}).get("href", "").endswith(".tif")
                                         for x in BAND_ASSETS + ["scl"] if x)]
        if not items:
            rec["skip"] = "немає сцен"; log.open("a").write(json.dumps(rec) + "\n"); continue
        epsg_of = lambda i: int(str(i["properties"].get("proj:code", i["properties"].get("proj:epsg"))).split(":")[-1])
        epsg = max({epsg_of(i) for i in items}, key=lambda g: sum(epsg_of(i) == g for i in items))
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
        to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform
        poly = sh_transform(to_utm, poly_ll)
        cells = choose_cells(poly, a.ring_km * 1000, a.max_patches)
        cell_ll = [sh_transform(to_ll, box(x, y, x + PATCH_M, y + PATCH_M)) for x, y in cells]
        rows = []
        for it in (i for i in items if epsg_of(i) == epsg and i["properties"].get("eo:cloud_cover", 100) <= a.max_cloud):
            fp = shape(it["geometry"])
            rows.append((it, [fp.intersection(c).area / c.area >= 0.99 for c in cell_ll]))
        keep = [j for j in range(len(cells)) if rows and sum(r[1][j] for r in rows) >= 0.9 * len(rows)]
        cells = [cells[j] for j in keep]
        if len(cells) < 4:
            rec["skip"] = f"мало фрагментів у сценах: {len(cells)}"; log.open("a").write(json.dumps(rec) + "\n"); continue
        boxes = [("ev", k, (x, y, x + PATCH_M, y + PATCH_M)) for k, (x, y) in enumerate(cells)]
        best = {}
        for it, cov in rows:
            if not all(cov[j] for j in keep):
                continue
            d = it["properties"]["datetime"][:10]
            key = (-it["properties"].get("eo:cloud_cover", 100), baseline(it))
            if d not in best or key > best[d][0]:
                best[d] = (key, it)
        dates = [(d, v[1]) for d, v in sorted(best.items())]
        region = Path(a.work) / ("sw_" + s["id"])
        shutil.rmtree(region, ignore_errors=True)
        got = []

        def scl_cloud(it):
            try:
                scl = read_asset(it["assets"]["scl"]["href"], [b for _, _, b in boxes], PX, Resampling.nearest, None,
                                 attempts=2)
            except Exception:  # noqa: BLE001
                return None
            return float(np.isin(scl, CLOUDY_SCL).mean())

        def fetch(d, it):
            t = len(got)
            try:
                write_date(t, d, it, boxes, region, epsg, PX, RES)
            except Exception:  # noqa: BLE001 - пошкоджена сцена: пропускаємо дату
                for p in (region / "zones").glob(f"*/*/{t}"):
                    shutil.rmtree(p, ignore_errors=True)
                return False
            got.append(d)
            return True

        post = [(d, it) for d, it in dates if date.fromisoformat(d) > D]
        # знімок доби D може бути і до, і після грози (доба MESH - 12 UTC D … 12 UTC D+1, проліт ~17 UTC):
        # його не беремо ні як опорний, ні як ціль; ціль - з D+1
        pre = [(d, it) for d, it in dates if date.fromisoformat(d) < D]
        tgt = None
        for j, (d, it) in enumerate(post):
            c = scl_cloud(it)
            if c is not None and c <= a.target_max_cloud and fetch(d, it):
                tgt = len(got) - 1
                prev = post[j - 1] if j > 0 else None
                break
        if tgt is None:
            rec["skip"] = "немає чистого знімка після граду"; log.open("a").write(json.dumps(rec) + "\n")
            shutil.rmtree(region, ignore_errors=True); continue
        ref = None
        for d, it in list(reversed(pre))[:a.max_pre_dates]:
            c = scl_cloud(it)
            if c is not None and c <= 0.1:
                ref = (d, it); break
        n_pre = 0
        for d, it in {x[0]: x for x in (prev, ref, pre[-1] if pre else None) if x}.values():
            n_pre += fetch(d, it) and date.fromisoformat(d) < D
        if n_pre == 0:
            rec["skip"] = "немає прочитаних знімків до граду"; log.open("a").write(json.dumps(rec) + "\n")
            shutil.rmtree(region, ignore_errors=True); continue
        ds = SEN12MSCRTSPatchDataset(root=region, roi_dir="zones", roi="ev", patch_indices=range(len(cells)),
                                     img_size=PX, target_mode="random_clean", target_max_cloud=0.3, seed=0,
                                     near_mode="prior", ref_select="latest_clean",
                                     forced_targets={k: tgt for k in range(len(cells))})
        tiles = {d: [] for d in DETS}
        tiles_valid, ref_dates = [], set()
        for i in range(len(cells)):
            sc, valid, td, rd = model_scores(models, ds, i)
            ref_dates.add(rd)
            for d in DETS:
                tiles[d].append(np.stack([pool_mean(x, valid, a.pool) for x in sc[d]]))
            tiles_valid.append(pool_mean(valid.astype(np.float32), np.ones_like(valid), a.pool)[None])
        tdate = date.fromisoformat(got[tgt])
        rdate = day_to_date(min(ref_dates))
        grids = {d: mosaic(cells, tiles[d], a.pool)[0] for d in DETS}
        vfrac, x0, ytop, step = mosaic(cells, tiles_valid, a.pool)
        H, W = vfrac.shape[-2:]
        X, Y = np.meshgrid(x0 + (np.arange(W) + 0.5) * step, ytop - (np.arange(H) + 0.5) * step)
        LON, LAT = to_ll(X, Y)
        # MESH з растрів каталогу (0,01°): найближчий вузол
        mr = np.load(Path(a.catalog) / "rasters" / f"{s['id']}.npz")
        def sample(arr):
            iy = np.clip(np.searchsorted(-mr["lat"], -LAT), 0, len(mr["lat"]) - 1)
            ix = np.clip(np.searchsorted(mr["lon"], LON), 0, len(mr["lon"]) - 1)
            inside = (LAT <= mr["lat"][0]) & (LAT >= mr["lat"][-1]) & (LON >= mr["lon"][0]) & (LON <= mr["lon"][-1])
            return np.where(inside, arr[iy, ix], np.nan).astype(np.float32)
        mesh, wmax = sample(mr["mesh"]), sample(mr["mesh_window_max"])
        dist = signed_dist_km(poly, X, Y)
        # CDL року - переважний клас у пікселі 80 м (вибірка 4×4 точок по 20 м)
        y = D.year
        if y not in cdl_src:
            cdl_src[y] = rasterio.open(get_national(y, a.cdl_dir))
        src = cdl_src[y]
        tr = Transformer.from_crs(f"EPSG:{epsg}", src.crs, always_xy=True).transform
        sub = (np.arange(4) + 0.5) * step / 4 - step / 2
        cls = []
        for dy in sub:
            for dx in sub:
                cx, cy = tr(X + dx, Y + dy)
                rr, cc = rasterio.transform.rowcol(src.transform, cx.ravel(), cy.ravel())
                win = rasterio.windows.Window.from_slices((min(rr), max(rr) + 1), (min(cc), max(cc) + 1))
                blk = src.read(1, window=win)
                cls.append(blk[np.array(rr) - min(rr), np.array(cc) - min(cc)].reshape(X.shape))
        cls = np.stack(cls)
        crop = np.apply_along_axis(lambda v: np.bincount(v, minlength=256).argmax(), 0, cls).astype(np.uint8)
        spc = s.get("spc_reports", [])
        sx, sy = to_utm([r["lon"] for r in spc], [r["lat"] for r in spc]) if spc else ([], [])
        spc_rc = np.array([[int((ytop - b) / step), int((xx - x0) / step)] for xx, b in zip(sx, sy)], int).reshape(-1, 2)
        bb = list(poly_ll.buffer(a.ring_km / 100).bounds)
        s1 = s1_available(bb, rdate, tdate, s1_cache)
        np.savez_compressed(out / f"{s['id']}.npz", ref_before_event=rdate < D,
                            **{f"score_{d}": grids[d].astype(np.float16) for d in DETS},
                            valid=(vfrac[0] >= 0.5), mesh=mesh, mesh_window_max=wmax, dist_km=dist, crop=crop,
                            ref_age_days=(tdate - rdate).days, s1=s1, month=tdate.month, days_after=(tdate - D).days,
                            spc_rc=spc_rc, px_km=step / 1000, lon=LON.astype(np.float32), lat=LAT.astype(np.float32))
        rec.update(target_date=str(tdate), ref_date=str(rdate), ref_before_event=rdate < D, days_after=(tdate - D).days, s1=s1,
                   n_patches=len(cells), grid=[int(H), int(W)])
        log.open("a").write(json.dumps(rec) + "\n")
        print(f"{s['id']}: ціль {tdate} (+{rec['days_after']} діб), опорний {rdate}, фрагментів {len(cells)}", flush=True)
        shutil.rmtree(region, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["events", "calib"])
    ap.add_argument("--models", default="results/hail_swath/models")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--catalog", default="data/hail_swath")
    ap.add_argument("--plan", default="data/hail_swath/us_zones_plan.json")
    ap.add_argument("--zones-root", default="/content/drive/MyDrive/dissertation_data/l2a_us")
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--min-crop", type=float, default=0.3)
    ap.add_argument("--ring-km", type=float, default=8.0)
    ap.add_argument("--max-patches", type=int, default=60)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--pre-days", type=int, default=60)
    ap.add_argument("--post-days", type=int, default=14)
    ap.add_argument("--max-cloud", type=float, default=60)
    ap.add_argument("--target-max-cloud", type=float, default=0.3)
    ap.add_argument("--max-pre-dates", type=int, default=6)
    ap.add_argument("--samples-per-patch", type=int, default=8)
    ap.add_argument("--collection", default="sentinel-2-l2a")
    ap.add_argument("--cdl-dir", default="/content/cdl_national")
    ap.add_argument("--work", default="/content/work_swath")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--out", default="/content/drive/MyDrive/dissertation_data/pred")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    models = load_models(a.models, a.seeds)
    (run_calib if a.mode == "calib" else run_events)(a, models)


if __name__ == "__main__":
    sys.exit(main())
