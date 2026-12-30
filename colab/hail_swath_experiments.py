"""
Стаття про детектор пошкоджень посівів (смуги граду MRMS MESH, США). Драйвер для Colab.

Етапи (запускаються по одному, кожен ідемпотентний і пушить результати в гілку hail-swath):
  check    - scripts/check_sources.py: які роки й джерела доступні (GPU не потрібен, кілька хвилин);
  catalog  - scripts/mrms_swaths.py: каталог смуг граду MESH >= 25 мм за травень–серпень обраних років
             + точкові звіти SPC (GPU не потрібен; ~2–4 год на 4 роки, переважно завантаження MESH);
  cdl      - scripts/cdl_filter.py: частка кукурудзи й сої в кожній смузі >= 50 км² і в кільці 3–15 км навколо
             за USDA CDL (CropScape); GPU не потрібен; ~1–3 год на 5 років, з продовженням;
  fetch_train - scripts/us_zones.py + scripts/fetch_s2_l2a.py: зони без граду для навчання (2021–2022),
             вибору епохи і калібрування (2023), ряди Sentinel-2 L2A квітень–жовтень. Дані (кілька ГБ)
             пишуться на Google Drive (DATA_ROOT), у репозиторій - лише план зон і manifest.json.
             Перед запуском змонтуй Drive: from google.colab import drive; drive.mount('/content/drive');
  train    - причинна залишкова U-Net (лише Sentinel-2) і σ-модель на зонах США, 5 запусків (насіння 0–4):
             навчання - зони 2021–2022, вибір епохи - зона val, звіт - одна калібрувальна зона 2023.
             Потрібен GPU (Runtime → T4 GPU) і змонтований Drive; ~15–25 хв на модель;
  calib    - оцінки детектора на 4 калібрувальних зонах 2023 (без граду) → $DATA/pred/calib.npz (Drive);
             CPU/GPU, ~30–60 хв;
  predict  - прогноз і оцінки для смуг 2024–2025 (кукурудза й соя >= 30 %) → $DATA/pred/<id>.npz (Drive) і
             data/hail_swath/pred_log/per_event_<shard>.jsonl (git). Довго (~1–2 хв на смугу): можна ділити
             на частини --shard K --n-shards N у кількох ноутбуках; повторний запуск продовжує;
  eval     - hail_swath_eval.py → results/hail_swath/summary.json (git); CPU, хвилини.
  predict/eval з --set ext - смуги 2021–2023 у pred_ext → summary_ext.json (розширений набір, окремо від тесту).

ВИКОРИСТАННЯ в Colab:
    1. Клітинка:  import os; from google.colab import userdata
                  os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
    2. Клітинка:  !curl -sfL -H "Authorization: token $GITHUB_TOKEN" -H "Accept: application/vnd.github.raw" \
                    -o hail_swath_experiments.py \
                    "https://api.github.com/repos/yankee-dail/dissertation-ndvi/contents/colab/hail_swath_experiments.py?ref=master" \
                    && python hail_swath_experiments.py check
    Етап catalog з іншими роками:  python hail_swath_experiments.py catalog --years 2022 2023 2024 2025
"""
import os
import re
import subprocess
import sys
import time

REPO = "/content/dissertation-ndvi"
BRANCH = "hail-swath"
BASE = "master"
PIP = "pip install -q cfgrib eccodes xarray rasterio shapely pyproj scipy requests mgrs"
DATA_ROOT = os.environ.get("HAIL_DATA_ROOT", "/content/drive/MyDrive/dissertation_data/l2a_us")


def mask(text):
    return re.sub(r"(ghp_|github_pat_)[A-Za-z0-9_]+", r"\1***", text)


def run(cmd, cwd=None, check=True, retries=1):
    for attempt in range(1, retries + 1):
        print(f"$ {mask(cmd)}" + (f"  (спроба {attempt}/{retries})" if retries > 1 else ""), flush=True)
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(mask(line), end="", flush=True)
        if p.wait() == 0:
            return 0
        if attempt < retries:
            time.sleep(20)
    if check:
        sys.exit(f"Команда впала (код {p.returncode}): {mask(cmd)}")
    return p.returncode


def commit_push(paths, message, remote):
    paths = [p for p in paths if os.path.exists(os.path.join(REPO, p))]
    if not paths:
        print("немає файлів для коміту", flush=True)
        return
    run("git add -f " + " ".join(paths), cwd=REPO)
    if run("git diff --cached --quiet", cwd=REPO, check=False) == 0:
        print("нічого нового комітити", flush=True)
        return
    run('git -c user.email="colab@example.com" -c user.name="Colab run" ' f'commit -m "{message}"', cwd=REPO)
    run(f"git push {remote} {BRANCH}", cwd=REPO, retries=3)


def checkout(remote):
    if not os.path.isdir(f"{REPO}/.git"):
        run(f"git clone {remote} {REPO}")
    run("git fetch origin", cwd=REPO)
    if run(f"git rev-parse --verify origin/{BRANCH}", cwd=REPO, check=False) == 0:
        run(f"git checkout -B {BRANCH} origin/{BRANCH}", cwd=REPO)
        run(f'git -c user.email="colab@example.com" -c user.name="Colab run" merge --no-edit origin/{BASE}', cwd=REPO)
    else:
        run(f"git checkout -B {BRANCH} origin/{BASE}", cwd=REPO)


def main():
    STAGES = ("check", "catalog", "cdl", "fetch_train", "train", "calib", "predict", "eval", "pseudo", "sens")
    if len(sys.argv) < 2 or sys.argv[1] not in STAGES:
        sys.exit("Етап: " + ", ".join(STAGES))
    stage, extra = sys.argv[1], sys.argv[2:]
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token:
        sys.exit("GITHUB_TOKEN відсутній - встанови os.environ['GITHUB_TOKEN'] у клітинці ноутбука")
    remote = f"https://x-access-token:{token}@github.com/yankee-dail/dissertation-ndvi.git"
    checkout(remote)
    for f in ("scripts/check_sources.py", "scripts/mrms_swaths.py", "scripts/mondrian.py", "scripts/cdl_filter.py",
              "scripts/us_zones.py", "scripts/hail_swath_predict.py", "scripts/hail_swath_eval.py",
              "scripts/pseudo_swaths.py"):
        if not os.path.exists(f"{REPO}/{f}"):
            sys.exit(f"{f} немає в гілці {BASE} - спершу закоміть і запуш його з Mac")
    run(PIP)
    os.makedirs(f"{REPO}/results/hail_swath", exist_ok=True)

    if stage == "check":
        run("python scripts/check_sources.py --out results/hail_swath/sources_check.json", cwd=REPO)
        commit_push(["results/hail_swath/sources_check.json"], "hail-swath: data source check", remote)

    if stage == "catalog":
        run("python scripts/mrms_swaths.py --selftest", cwd=REPO)
        years = extra[extra.index("--years") + 1:] if "--years" in extra else ["2022", "2023", "2024", "2025"]
        for y in years:
            out = f"data/hail_swath/events_{y}.jsonl"
            # растри смуг (маленькі npz) і каталог - у репо; кеш MESH - ні
            run(f"python scripts/mrms_swaths.py --years {y} --months 5 8 --spc --out {out} "
                f"--rasters data/hail_swath/rasters --cache /content/mrms_cache", cwd=REPO, check=False)
            commit_push([out, "data/hail_swath/rasters"], f"hail-swath: MESH swath catalog {y}", remote)


    if stage == "cdl":
        run("python scripts/cdl_filter.py --selftest", cwd=REPO)
        years = extra[extra.index("--years") + 1:] if "--years" in extra else ["2021", "2022", "2023", "2024", "2025"]
        for y in years:
            out = f"data/hail_swath/cdl_{y}.jsonl"
            run(f"python scripts/cdl_filter.py --events data/hail_swath/events_{y}.jsonl --out {out} --workers 4",
                cwd=REPO, check=False)
            commit_push([out], f"hail-swath: CDL crop fractions {y}", remote)

    if stage == "fetch_train":
        import json as _json
        if not os.path.isdir("/content/drive/MyDrive") and DATA_ROOT.startswith("/content/drive"):
            sys.exit("Google Drive не змонтовано: виконай у клітинці from google.colab import drive; "
                     "drive.mount('/content/drive') і запусти знову")
        os.makedirs(DATA_ROOT, exist_ok=True)
        run("python scripts/us_zones.py --events " + " ".join(f"data/hail_swath/events_{y}.jsonl" for y in
            range(2021, 2026)), cwd=REPO)
        commit_push(["data/hail_swath/us_zones_plan.json", "configs/us_zones"], "hail-swath: US training zones", remote)
        rows = _json.load(open(f"{REPO}/data/hail_swath/us_zones_plan.json"))
        only = extra[extra.index("--only") + 1:] if "--only" in extra else None
        for r in rows:
            if only and r["region"] not in only:
                continue
            done = f"{DATA_ROOT}/{r['region']}/.done"
            if os.path.exists(done):
                print(f"{r['region']}: уже завантажено", flush=True)
                continue
            rc = run(f"python scripts/fetch_s2_l2a.py --zones {r['zones']} --grid {r['grid']} --year {r['year']} "
                     f"--start {r['year']}-04-01 --end {r['year']}-10-31 --region {r['region']} --out {DATA_ROOT}",
                     cwd=REPO, check=False)
            if rc == 0:
                open(done, "w").write("ok")
                os.makedirs(f"{REPO}/data/hail_swath/manifests", exist_ok=True)
                run(f"cp {DATA_ROOT}/{r['region']}/manifest.json data/hail_swath/manifests/{r['region']}.json", cwd=REPO)
                commit_push([f"data/hail_swath/manifests/{r['region']}.json"], f"hail-swath: L2A {r['region']}", remote)

    if stage == "train":
        import json as _json
        import torch
        if not torch.cuda.is_available():
            print("УВАГА: GPU не знайдено - навчання на CPU буде в рази довшим (Runtime → Change runtime type → T4 GPU)",
                  flush=True)
        if not os.path.isdir(DATA_ROOT):
            sys.exit(f"немає даних {DATA_ROOT}: змонтуй Drive і спершу виконай етап fetch_train")
        rows = _json.load(open(f"{REPO}/data/hail_swath/us_zones_plan.json"))
        tr = " ".join(f"--train-roi {r['region']}/zones/train" for r in rows if r["role"] == "train")
        va = [f"{r['region']}/zones/val" for r in rows if r["role"] == "val"][0]
        cal = [f"{r['region']}/zones/calib" for r in rows if r["role"] == "calib"]
        # te - звіт про точність; uq - лише для власного звіту σ-моделі про покриття (на ваги не впливає:
        # епоха обирається на va). Пороги детектора потім калібруються окремо на всіх зонах 2023.
        te, uq = cal[0], cal[1]
        common = (f"--root {DATA_ROOT} {tr} --img-size 128 --epochs 10 --samples-per-patch 8 "
                  f"--near-mode prior --ref-select latest_clean")
        seeds = extra[extra.index("--seeds") + 1:] if "--seeds" in extra else ["0", "1", "2", "3", "4"]
        out = "results/hail_swath/models"
        os.makedirs(f"{REPO}/{out}", exist_ok=True)
        for sd in seeds:
            s2 = f"{out}/step2_causal_seed{sd}"
            if not os.path.exists(f"{REPO}/{s2}/model.pt"):
                run(f"bash -o pipefail -c 'python scripts/train_step2.py {common} --val-roi {va} --test-roi {te} "
                    f"--seed {sd} --out {s2} 2>&1 | tee {s2}.log'", cwd=REPO)
            un = f"{out}/unc_causal_seed{sd}"
            if not os.path.exists(f"{REPO}/{un}/model.pt"):
                run(f"bash -o pipefail -c 'python scripts/train_step2_uncertainty.py {common} --calib-roi {uq} "
                    f"--select-roi {va} --test-roi {te} --seed {sd} --out {un} 2>&1 | tee {un}.log'", cwd=REPO)
            commit_push([s2, f"{s2}.log", un, f"{un}.log"], f"hail-swath: US causal models seed {sd}", remote)

    if stage == "pseudo":
        # псевдосмуги 2024–2025: реальні смуги, перенесені на 60–120 км туди, де граду не було (кеш MRMS - на Drive)
        cache = os.path.join(os.path.dirname(DATA_ROOT), "mrms_cache")
        cdl_dir = os.path.join(os.path.dirname(DATA_ROOT), "cdl_national")   # на Drive: завантажується один раз
        rc = run(f"python scripts/pseudo_swaths.py --years 2024 2025 --out data/hail_swath/pseudo --mrms-cache {cache} "
                 f"--cdl-dir {cdl_dir}",
                 cwd=REPO, check=False)
        commit_push(["data/hail_swath/pseudo"], "hail-swath: pseudo-swaths in hail-free areas", remote)
        if rc:
            sys.exit("pseudo зупинився з помилкою - запусти ту саму команду ще раз, готові псевдосмуги буде пропущено")

    if stage in ("calib", "predict", "eval", "sens"):
        pred = os.path.join(os.path.dirname(DATA_ROOT), "pred")
        os.makedirs(pred, exist_ok=True)
        seeds = [sd for sd in "01234" if os.path.exists(f"{REPO}/results/hail_swath/models/unc_causal_seed{sd}/model.pt")]
        if not seeds:
            sys.exit("немає навчених моделей - спершу етап train")
        sd = " ".join(seeds)
        run("python scripts/hail_swath_predict.py --selftest", cwd=REPO)
    # --set main: тест 2024–2025 (перший запуск); ext: смуги 2021–2023 (розширений набір, 2021–2022 - роки навчання,
    # 2023 - рік калібрування); main2: 2024–2025 наново, з оцінкою dndre; pseudo: псевдосмуги 2024–2025 без граду
    sset = extra[extra.index("--set") + 1] if "--set" in extra else "main"
    SETS = {"main": ("", "2024 2025", "data/hail_swath"), "ext": ("_ext", "2021 2022 2023", "data/hail_swath"),
            "main2": ("_v2", "2024 2025", "data/hail_swath"), "pseudo": ("_pseudo", "2024 2025", "data/hail_swath/pseudo")}
    if sset not in SETS:
        sys.exit("--set " + " | ".join(SETS))
    sfx, years_set, catalog = SETS[sset]
    pred_set = pred + sfx
    calib_npz = f"{pred}_v2/calib.npz" if os.path.exists(f"{pred}_v2/calib.npz") else f"{pred}/calib.npz"
    if stage == "calib":
        out_c = f"{pred}_v2" if sset in ("main2", "pseudo") else pred
        os.makedirs(out_c, exist_ok=True)
        run(f"python scripts/hail_swath_predict.py --mode calib --seeds {sd} --zones-root {DATA_ROOT} --out {out_c}",
            cwd=REPO)
    if stage == "predict":
        shard = extra[extra.index("--shard") + 1] if "--shard" in extra else "0"
        nsh = extra[extra.index("--n-shards") + 1] if "--n-shards" in extra else "1"
        log_dir = f"{REPO}/data/hail_swath/pred_log"
        os.makedirs(log_dir, exist_ok=True)
        rc = run(f"python scripts/hail_swath_predict.py --mode events --years {years_set} --seeds {sd} --catalog {catalog} "
                 f"--zones-root {DATA_ROOT} --out {pred_set}/shard{shard} --shard {shard} --n-shards {nsh} "
                 f"--cdl-dir {os.path.join(os.path.dirname(DATA_ROOT), 'cdl_national')}",
                 cwd=REPO, check=False)
        log = f"data/hail_swath/pred_log/per_event{sfx}_{shard}.jsonl"
        run(f"cp {pred_set}/shard{shard}/per_event.jsonl {log}", cwd=REPO, check=False)
        commit_push([log], f"hail-swath: predict {sset} shard {shard}", remote)
        if rc:
            sys.exit("predict зупинився з помилкою - запусти ту саму команду ще раз, готові смуги буде пропущено")
    if stage in ("eval", "sens"):
        import glob
        tmp = f"/content/pred_all{sfx}"
        os.makedirs(tmp, exist_ok=True)
        # копія на локальний диск Colab: довге читання з Google Drive обривається (Transport endpoint is not connected)
        import shutil, time as _t
        files = sorted(glob.glob(f"{pred_set}/shard*/*.npz"))
        print(f"копіюю {len(files)} файлів подій з Drive на локальний диск", flush=True)
        for i, f in enumerate(files):
            dst = os.path.join(tmp, os.path.basename(f))
            if os.path.islink(dst):
                os.remove(dst)
            if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(f):
                continue
            for attempt in range(4):
                try:
                    shutil.copyfile(f, dst + ".part"); os.replace(dst + ".part", dst)
                    break
                except OSError as e:
                    print(f"   {os.path.basename(f)}: {e}; повтор через 20 с", flush=True)
                    _t.sleep(20)
            else:
                sys.exit("Drive не відповідає: перезапусти клітинку drive.mount(..., force_remount=True) і eval ще раз")
            if (i + 1) % 100 == 0:
                print(f"   скопійовано {i + 1}/{len(files)}", flush=True)
    if stage == "eval":
        # додаткові параметри оцінювання - після «--», напр.: eval --set main2 --tag _cfar -- --modes cfar lcp
        tag = extra[extra.index("--tag") + 1] if "--tag" in extra else ""
        ev_args = " ".join(extra[extra.index("--") + 1:]) if "--" in extra else ""
        outj = f"results/hail_swath/summary{sfx}{tag}.json"
        run(f"python scripts/hail_swath_eval.py --events {tmp} --calib {calib_npz} --out {outj} {ev_args}", cwd=REPO)
        commit_push([outj], f"hail-swath: evaluation summary {sset}{tag}", remote)
    if stage == "sens":
        # перевірки стійкості для рецензії: CFAR і локалізований конформний поріг; відстань між квадратами,
        # дві половини кільця, інше кільце й розмір квадратів (лише α = 0,1, бутстреп 500)
        base = "--alphas 0.1 --boot 500"
        variants = [("_cfar_lcp", "--modes local cfar lcp --dets ndvi ndre dndvi dndre"),
                    ("_gap04", "--modes local --dets ndvi dndvi --local-gap-km 0.4"),
                    ("_gap08", "--modes local --dets ndvi dndvi --local-gap-km 0.8"),
                    ("_halves", "--modes local --dets ndvi dndvi --local-split halves"),
                    ("_ring3_6", "--modes local --dets ndvi dndvi --local-ring 3 6"),
                    ("_ring5_8", "--modes local --dets ndvi dndvi --local-ring 5 8"),
                    ("_block16", "--modes local --dets ndvi dndvi --local-block-km 1.6"),
                    ("_block32", "--modes local --dets ndvi dndvi --local-block-km 3.2")]
        only = extra[extra.index("--only") + 1].split(",") if "--only" in extra else None
        for tag, args in variants:
            if only and tag.strip("_") not in only:
                continue
            outj = f"results/hail_swath/summary{sfx}{tag}.json"
            if os.path.exists(f"{REPO}/{outj}"):
                print("готово раніше:", outj, flush=True); continue
            run(f"python scripts/hail_swath_eval.py --events {tmp} --calib {calib_npz} --out {outj} {base} {args}", cwd=REPO)
            commit_push([outj], f"hail-swath: sensitivity {sset}{tag}", remote)


if __name__ == "__main__":
    main()
