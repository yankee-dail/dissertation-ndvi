#!/usr/bin/env python3
"""
Крок 1 плану «Детектор пошкоджень посівів: перевірка на радарних смугах граду (США)».
Перевіряє, які роки й джерела даних справді доступні, ДО того як щось завантажувати масово.

Що перевіряється:
  1. MRMS MESH (добовий максимум) в архіві NOAA на AWS: назва продукту, перша й остання дата, днів за роками.
  2. Один файл MESH на день сильного граду: чи читається GRIB2, сітка, скільки пікселів MESH >= 25 мм.
  3. Архів IEM mtarchive (Iowa State) - чи є там MESH до появи архіву на AWS.
  4. USDA Cropland Data Layer у Planetary Computer - за які роки.
  5. Звіти SPC про град (точкові) - річний файл і добові файли.
  6. Sentinel-2 L2A в Earth Search - кількість сцен над Айовою в липні кожного року.
  7. Sentinel-1 RTC у Planetary Computer - кількість сцен над Айовою (для маски доступності джерел).
  8. ERA5-Land через Open-Meteo archive - один запит (при 429 чекає, не обходить ліміт).

Мережа потрібна (Colab). Ключі й токени не потрібні.
    pip install -q requests cfgrib eccodes xarray
    python check_sources.py --out sources_check.json
"""
import argparse
import gzip
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter

import requests

S3 = "https://noaa-mrms-pds.s3.amazonaws.com"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
IOWA_BBOX = [-96.6, 40.4, -90.1, 43.5]
CORN_BELT_BBOX = [-104.0, 37.0, -89.0, 49.0]   # NE, KS, SD, MN, IA
YEARS = list(range(2015, 2026))
UA = {"User-Agent": "dissertation-ndvi source check (research)"}


def get(url, **kw):
    """GET з повторами; на 429 чекає (Retry-After або 60 с) і пробує ще раз."""
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)
        except requests.RequestException as e:
            print(f"   мережа: {e}", flush=True)
            time.sleep(10)
            continue
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 60))
            print(f"   429 від {url.split('/')[2]} - чекаю {wait} с", flush=True)
            time.sleep(wait)
            continue
        return r
    return None


def s3_list(prefix, delimiter="/"):
    """Усі CommonPrefixes (теки) або ключі під prefix, з пагінацією."""
    out, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "delimiter": delimiter, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = get(S3 + "/", params=params)
        if r is None or r.status_code != 200:
            return out, (r.status_code if r is not None else "нема відповіді")
        root = ET.fromstring(r.content)
        out += [p.find("s3:Prefix", NS).text for p in root.findall("s3:CommonPrefixes", NS)]
        out += [k.find("s3:Key", NS).text for k in root.findall("s3:Contents", NS)]
        if root.findtext("s3:IsTruncated", namespaces=NS) == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        else:
            return out, 200


def check_mrms(res):
    print("\n[1] MRMS на AWS", flush=True)
    products, status = s3_list("CONUS/")
    mesh = sorted(p for p in products if "MESH" in p.upper())
    print(f"   продуктів CONUS: {len(products)} (HTTP {status}); з MESH: {mesh}", flush=True)
    res["mrms_products_mesh"] = mesh
    daily = [p for p in mesh if "1440" in p]
    if not daily:
        res["mrms_daily"] = None
        print("   добового продукту MESH_Max_1440min не знайдено", flush=True)
        return None
    prod = daily[0]
    dates, _ = s3_list(prod)
    days = sorted(re.findall(r"(\d{8})/$", d)[0] for d in dates if re.search(r"\d{8}/$", d))
    per_year = Counter(d[:4] for d in days)
    res["mrms_daily"] = {"product": prod, "first": days[0] if days else None, "last": days[-1] if days else None,
                         "days_per_year": dict(sorted(per_year.items()))}
    print(f"   {prod}: {days[0] if days else '-'} … {days[-1] if days else '-'}; днів за роками {dict(sorted(per_year.items()))}",
          flush=True)
    return prod


def check_mesh_file(res, prod, day):
    print(f"\n[2] Один файл MESH, {day}", flush=True)
    keys, _ = s3_list(f"{prod}{day}/", delimiter="")
    keys = [k for k in keys if k.endswith(".grib2.gz")]
    if not keys:
        res["mesh_sample"] = {"day": day, "error": "немає файлів"}
        print("   файлів немає", flush=True)
        return
    # добовий максимум, що закінчується найближче до 12:00 UTC наступного дня, тут - останній файл дня
    key = keys[-1]
    r = get(f"{S3}/{key}")
    info = {"day": day, "key": key, "files_that_day": len(keys), "bytes": len(r.content) if r is not None else None}
    try:
        import numpy as np
        import xarray as xr
        raw = gzip.decompress(r.content)
        path = "/tmp/mesh_sample.grib2"
        open(path, "wb").write(raw)
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
        var = list(ds.data_vars)[0]
        a = ds[var]
        lat, lon = a.latitude.values, a.longitude.values
        lon = np.where(lon > 180, lon - 360, lon)
        w, s, e, n = CORN_BELT_BBOX
        sub = a.values[np.ix_((lat >= s) & (lat <= n), (lon >= w) & (lon <= e))]
        sub = np.where(sub < 0, 0, sub)
        cell_km2 = 1.0  # сітка MRMS 0,01° ≈ 1 км
        info.update({"var": var, "units": a.attrs.get("units"), "shape": list(a.shape),
                     "lat": [float(lat.min()), float(lat.max())], "lon": [float(lon.min()), float(lon.max())],
                     "corn_belt_max_mm": float(sub.max()),
                     "corn_belt_km2_mesh_ge_25mm": float((sub >= 25).sum() * cell_km2),
                     "corn_belt_km2_mesh_ge_40mm": float((sub >= 40).sum() * cell_km2)})
        print(f"   {var} [{info['units']}], сітка {info['shape']}; Кукурудзяний пояс: max {info['corn_belt_max_mm']:.1f} мм, "
              f"MESH>=25 мм на {info['corn_belt_km2_mesh_ge_25mm']:.0f} км²", flush=True)
    except Exception as e:  # noqa: BLE001 - фіксуємо будь-яку причину, щоб знати, що лагодити
        info["decode_error"] = f"{type(e).__name__}: {e}"
        print(f"   не вдалося прочитати GRIB2: {info['decode_error']}", flush=True)
    res["mesh_sample"] = info


def check_iem(res):
    print("\n[3] IEM mtarchive (MESH до архіву AWS)", flush=True)
    found = {}
    for y in (2016, 2018, 2019, 2020):
        url = f"https://mtarchive.geol.iastate.edu/{y}/07/01/mrms/ncep/"
        r = get(url)
        if r is None or r.status_code != 200:
            found[y] = f"HTTP {r.status_code if r is not None else '-'}"
        else:
            found[y] = sorted(set(re.findall(r'href="([^"/]*MESH[^"/]*)/?"', r.text)))
        print(f"   {y}-07-01: {found[y]}", flush=True)
    res["iem_mtarchive_mesh"] = found


def stac_count(api, collection, bbox, dt, limit=500):
    body = {"collections": [collection], "bbox": bbox, "datetime": dt, "limit": limit}
    try:
        r = requests.post(f"{api}/search", json=body, headers=UA, timeout=120)
    except requests.RequestException as e:
        return f"мережа: {e}"
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    js = r.json()
    n = js.get("numberMatched") or js.get("context", {}).get("matched")
    return n if n is not None else len(js.get("features", []))


def check_cdl(res):
    print("\n[4] USDA CDL у Planetary Computer", flush=True)
    api = "https://planetarycomputer.microsoft.com/api/stac/v1"
    r = get(f"{api}/collections/usda-cdl")
    if r is None or r.status_code != 200:
        res["cdl"] = f"HTTP {r.status_code if r is not None else '-'}"
        print(f"   {res['cdl']}", flush=True)
        return
    years = {}
    for y in YEARS:
        years[y] = stac_count(api, "usda-cdl", IOWA_BBOX, f"{y}-01-01T00:00:00Z/{y}-12-31T23:59:59Z")
    res["cdl"] = {"extent": r.json().get("extent", {}).get("temporal"), "items_over_iowa": years}
    print(f"   часовий охват: {res['cdl']['extent']}; елементів над Айовою: {years}", flush=True)


def check_spc(res):
    print("\n[5] Звіти SPC про град", flush=True)
    out = {}
    for name in ("1955-2024_hail.csv.zip", "1955-2023_hail.csv.zip"):
        url = f"https://www.spc.noaa.gov/wcm/data/{name}"
        try:
            r = requests.head(url, headers=UA, timeout=60, allow_redirects=True)
            out[name] = r.status_code
        except requests.RequestException as e:
            out[name] = str(e)
    for d in ("210710", "230701", "250615"):
        r = get(f"https://www.spc.noaa.gov/climo/reports/{d}_rpts_filtered_hail.csv")
        out[f"daily_{d}"] = (f"{r.status_code}, рядків {len(r.text.splitlines()) - 1}" if r is not None else "-")
    res["spc"] = out
    print(f"   {out}", flush=True)


def check_s2(res):
    print("\n[6] Sentinel-2 L2A в Earth Search (Айова, липень)", flush=True)
    api = "https://earth-search.aws.element84.com/v1"
    n = {y: stac_count(api, "sentinel-2-l2a", IOWA_BBOX, f"{y}-07-01T00:00:00Z/{y}-07-31T23:59:59Z")
         for y in range(2018, 2026)}
    res["s2_l2a_iowa_july"] = n
    print(f"   сцен: {n}", flush=True)


def check_s1(res):
    print("\n[7] Sentinel-1 RTC у Planetary Computer (Айова, липень)", flush=True)
    api = "https://planetarycomputer.microsoft.com/api/stac/v1"
    n = {y: stac_count(api, "sentinel-1-rtc", IOWA_BBOX, f"{y}-07-01T00:00:00Z/{y}-07-31T23:59:59Z")
         for y in range(2019, 2026)}
    res["s1_rtc_iowa_july"] = n
    print(f"   сцен: {n}  (після грудня 2021 літає лише Sentinel-1A до появи 1C)", flush=True)


def check_era5(res):
    print("\n[8] ERA5-Land через Open-Meteo archive", flush=True)
    r = get("https://archive-api.open-meteo.com/v1/archive",
            params={"latitude": 42.0, "longitude": -93.6, "start_date": "2023-07-01", "end_date": "2023-07-03",
                    "daily": "temperature_2m_max,precipitation_sum", "models": "era5_land"})
    res["era5_land"] = (r.status_code if r is not None else "-")
    if r is not None and r.status_code == 200:
        res["era5_land"] = {"status": 200, "sample": r.json().get("daily")}
    print(f"   {res['era5_land']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sources_check.json")
    ap.add_argument("--sample-day", default=None, help="YYYYMMDD для пробного файлу MESH; типово - 15 липня року з даними")
    a = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    prod = check_mrms(res)
    if prod:
        d = res["mrms_daily"]
        day = a.sample_day or (str(max(int(y) for y in d["days_per_year"])) + "0715" if d["days_per_year"] else None)
        if day:
            check_mesh_file(res, prod, day)
    check_iem(res)
    check_cdl(res)
    check_spc(res)
    check_s2(res)
    check_s1(res)
    check_era5(res)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1, default=str)
    print(f"\nЗбережено {a.out}. Скопіюй увесь вивід вище у чат.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
