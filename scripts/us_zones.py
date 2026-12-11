#!/usr/bin/env python3
"""
Крок 3: зони Sentinel-2 для навчання, вибору епохи й калібрування моделі США (без граду).

Поділ за роками (погоджено): навчання 2021–2022 (+1 регіон вибору епохи), калібрування 2023, тест - смуги 2024–2025.
Кандидати - центри округів з інтенсивною кукурудзою й соєю в Айові, Небрасці, Міннесоті й
Південній Дакоті (CANDIDATES нижче). Зона - прямокутник --half-km навколо центру. Зона
придатна в році Y, якщо в травні–серпні Y жоден полігон смуги MESH >= 25 мм із каталогу (будь-якої
площі) не підходив ближче ніж на --clear-km до зони. Ролі:
    train  - 2021 і 2022, по --n-train регіонів на рік;
    val    - 2022, 1 регіон (вибір епохи за L1);
    calib  - 2023, по --n-calib регіонів (з різних штатів, якщо вистачає).
Для кожного регіону-року пишеться configs/us_zones/<region>.json у форматі fetch_s2_l2a.py
({"<роль>": {"bbox": [...], "n": N}}) і план data/hail_swath/us_zones_plan.json:
    [{"region": "us_IA_story_2021", "grid": "MGRS-15TVG", "year": 2021, "role": "train", "zones": "..."}].
Плитка MGRS обирається за центром зони (пакет mgrs).

    python scripts/us_zones.py --events data/hail_swath/events_20*.jsonl
"""
import argparse
import json
import math
import sys
from pathlib import Path

CANDIDATES = [  # назва, штат, lon, lat (центри округів з високою часткою кукурудзи й сої)
    ("story", "IA", -93.45, 42.05), ("hamilton", "IA", -93.70, 42.38), ("sioux", "IA", -96.05, 43.08),
    ("blackhawk", "IA", -92.32, 42.47), ("washington", "IA", -91.72, 41.33), ("kossuth", "IA", -94.20, 43.20),
    ("buenavista", "IA", -95.15, 42.74), ("carroll", "IA", -94.86, 42.04), ("grundy", "IA", -92.79, 42.40),
    ("mitchell", "IA", -92.79, 43.36), ("cedar", "IA", -91.13, 41.77), ("page", "IA", -95.15, 40.74),
    ("york", "NE", -97.60, 40.87), ("platte", "NE", -97.52, 41.57), ("dixon", "NE", -96.88, 42.49),
    ("cuming", "NE", -96.79, 41.92), ("hall", "NE", -98.50, 40.87), ("gage", "NE", -96.69, 40.26),
    ("renville", "MN", -94.95, 44.72), ("faribault", "MN", -93.95, 43.67), ("redwood", "MN", -95.25, 44.40),
    ("martin", "MN", -94.55, 43.67), ("stearns", "MN", -94.60, 45.55), ("waseca", "MN", -93.59, 44.02),
    ("brookings", "SD", -96.79, 44.37), ("lincoln", "SD", -96.72, 43.28), ("spink", "SD", -98.35, 44.94),
    ("cass", "ND", -97.25, 46.93), ("richland", "ND", -96.95, 46.27),
]


def km_box(lon, lat, half_km):
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * math.cos(math.radians(lat)))
    return [round(lon - dlon, 4), round(lat - dlat, 4), round(lon + dlon, 4), round(lat + dlat, 4)]


def swath_boxes(event_files):
    """Полігони смуг за роками (shapely, WGS84)."""
    from shapely.geometry import shape
    out = {}
    for f in event_files:
        for line in open(f):
            d = json.loads(line)
            for s in d["swaths"]:
                out.setdefault(int(d["day"][:4]), []).append(shape(s["polygon"]))
    return out


def clear_of_hail(zone, polys, clear_km):
    """True, якщо жодна смуга (за полігоном, не за охопленням) не ближче clear_km до зони."""
    from shapely.geometry import box
    x0, y0, x1, y1 = zone
    lat = (y0 + y1) / 2
    k = math.cos(math.radians(lat))
    # простий рівнокутний масштаб: градуси довготи множимо на cos(lat), щоб відстань була в км
    z = box(x0 * k, y0, x1 * k, y1)
    for p in polys:
        a0, b0, a1, b1 = p.bounds
        if a1 < x0 - 1 or a0 > x1 + 1 or b1 < y0 - 1 or b0 > y1 + 1:
            continue
        from shapely.affinity import scale
        q = scale(p, xfact=k, yfact=1, origin=(0, 0))
        if z.distance(q) * 111.32 < clear_km:
            return False
    return True


def mgrs_tile(lon, lat):
    import mgrs
    return "MGRS-" + mgrs.MGRS().toMGRS(lat, lon, MGRSPrecision=0)


def plan(event_files, half_km=12.5, clear_km=5.0, n_train=4, n_calib=4, n_patches=36):
    boxes = swath_boxes(event_files)
    roles = [(2021, "train", n_train), (2022, "train", n_train), (2022, "val", 1), (2021, "val", 1),
             (2023, "calib", n_calib)]
    used, rows, report = {}, [], []
    for year, role, n in roles:
        if role == "val" and any(r["role"] == "val" for r in rows):
            continue  # один регіон для вибору епохи: 2022, а якщо там немає - 2021
        train_names = {k[0] for k, v in used.items() if v == "train"}
        ok = [c for c in CANDIDATES if clear_of_hail(km_box(c[2], c[3], half_km), boxes.get(year, []), clear_km)
              and (c[0], year) not in used and not (role == "val" and c[0] in train_names)]
        report.append((year, role, len(ok)))
        picked, states = [], set()
        for c in ok:  # спершу по одному з кожного штату, потім решта
            if c[1] not in states:
                picked.append(c); states.add(c[1])
        picked += [c for c in ok if c not in picked]
        for name, st, lon, lat in picked[:n]:
            used[(name, year)] = role
            rows.append({"region": f"us_{st}_{name}_{year}", "state": st, "grid": mgrs_tile(lon, lat), "year": year,
                         "role": role, "zone": {role: {"bbox": km_box(lon, lat, half_km), "n": n_patches}}})
    return rows, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--half-km", type=float, default=12.5)
    ap.add_argument("--clear-km", type=float, default=5.0)
    ap.add_argument("--n-train", type=int, default=4)
    ap.add_argument("--n-calib", type=int, default=4)
    ap.add_argument("--n-patches", type=int, default=36)
    ap.add_argument("--configs", default="configs/us_zones")
    ap.add_argument("--out", default="data/hail_swath/us_zones_plan.json")
    a = ap.parse_args()
    rows, report = plan(a.events, a.half_km, a.clear_km, a.n_train, a.n_calib, a.n_patches)
    for year, role, n in report:
        print(f"{year} {role}: придатних кандидатів без граду {n}")
    Path(a.configs).mkdir(parents=True, exist_ok=True)
    for r in rows:
        p = Path(a.configs) / f"{r['region']}.json"
        p.write_text(json.dumps(r["zone"], indent=1))
        r["zones"] = str(p)
        print(f"  {r['role']:5s} {r['region']:28s} {r['grid']}  {r['zone'][r['role']]['bbox']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    if sum(r["role"] == "train" for r in rows) < 4 or not any(r["role"] == "calib" for r in rows):
        sys.exit("замало зон без граду - зменш --clear-km або додай кандидатів")


if __name__ == "__main__":
    main()
