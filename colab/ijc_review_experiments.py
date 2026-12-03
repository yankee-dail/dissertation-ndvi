"""
Рецензія IJC (В. Антонів, 03.12.2026), пункти 3 і 4 - два експерименти БЕЗ нового навчання:
  A. conformal_unnormalized.py      - конформний базовий метод без σ (стала ширина) проти μ ± q·σ;
  B. uncrtaints_protocol_factors.py - UnCRtainTS: ціль × вхід × маска, розклад «0,0236 проти 0,0465».
Дані: лише s2_america_test (тест) і s2_asiaEast_test (калібрування); S1 не потрібен.
Ваги наших моделей уже в гілці monograph-experiments; ваги UnCRtainTS noSAR_1 - з pCloud.

ВИКОРИСТАННЯ в Colab (Runtime -> Change runtime type -> T4 GPU):
    1. Клітинка:  import os; from google.colab import userdata
                  os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")
    2. Клітинка:  !curl -sfL -H "Authorization: token $GITHUB_TOKEN" -o ijc_review_experiments.py \
                    https://raw.githubusercontent.com/yankee-dail/dissertation-ndvi/monograph-experiments/colab/ijc_review_experiments.py \
                    && python ijc_review_experiments.py
    Лише один експеримент:  python ijc_review_experiments.py A   (або B)

Ідемпотентний: після кожного seed / кожної конфігурації - коміт і push у гілку ijc-review-experiments;
повторний запуск після скидання сесії продовжує з того місця, де зупинився.
Орієнтовно на T4: A - 15-25 хв на seed, B - 1-2 год загалом (переважно читання 30 кадрів на фрагмент).
"""
import os
import re
import subprocess
import sys
import time

REPO = "/content/dissertation-ndvi"
BRANCH = "ijc-review-experiments"
BASE = "monograph-experiments"
SEEDS = [0, 1, 2, 3, 4]
ARCHIVES = {
    "s2_america_test": "19c7a11d81c1a574f5876ec8e21dfec7f101677704021a6191146e59625670419e8606aa1efb5a9f39c74700a4830875f87025ce4b8a9de9e6fcbf35d233276f",
    "s2_asiaEast_test": "0c6265aa1fe2bb88c5a05e4fa0335cf50950efc0da9e4bc62677f40f958d1acbfba4fb039e78b0071df97eb9bd39efa628b427a620716849aa8d99f8dd2f634d",
}
UNCRT_DIR = "/content/UnCRtainTS"
UNCRT_WEIGHTS = f"{UNCRT_DIR}/results"
UNCRT_EXPERIMENT = "noSAR_1"
PCLOUD_CODE = "kZsdbk0Z5Y2Y2UEm48XLwOvwSVlL8R2L3daV"
OUT_A = "results/ijc_review/conformal_unnormalized"
OUT_B = "results/ijc_review/uncrtaints_factors"


def mask(text):
    return re.sub(r"(ghp_|github_pat_)[A-Za-z0-9_]+", r"\1***", text)


def run(cmd, cwd=None, check=True, retries=1):
    for attempt in range(1, retries + 1):
        print(f"$ {mask(cmd)}" + (f"  (спроба {attempt}/{retries})" if retries > 1 else ""), flush=True)
        proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(mask(line), end="", flush=True)
        if proc.wait() == 0:
            return 0
        if attempt < retries:
            time.sleep(20)
    if check:
        sys.exit(f"Команда впала (код {proc.returncode}): {mask(cmd)}")
    return proc.returncode


def check_token(token):
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request("https://api.github.com/repos/yankee-dail/dissertation-ndvi",
                                 headers={"Authorization": f"Bearer {token.strip()}",
                                          "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req) as r:
            perms = json.load(r).get("permissions", {})
    except urllib.error.HTTPError as e:
        hints = {401: "токен недійсний, прострочений або відкликаний - створи новий і онови Colab Secret",
                 403: "токену заборонено доступ (SSO/обмеження організації чи rate limit)",
                 404: "токен не має доступу до цього приватного репо (fine-grained: додай репо, Contents: Read and write)"}
        sys.exit(f"Перевірка GITHUB_TOKEN: HTTP {e.code} - {hints.get(e.code, e.reason)}")
    if not perms.get("push"):
        sys.exit("GITHUB_TOKEN без права запису - потрібен Contents: Read and write (або scope 'repo')")
    print("GITHUB_TOKEN: доступ із правом запису - ок", flush=True)


def commit_push(paths, message, remote):
    run("git add -f " + " ".join(paths), cwd=REPO)
    if run("git diff --cached --quiet", cwd=REPO, check=False) == 0:
        print("нічого нового комітити", flush=True)
        return
    run('git -c user.email="colab@example.com" -c user.name="Colab GPU run" '
        f'commit -m "{message}"', cwd=REPO)
    run(f"git push {remote} {BRANCH}", cwd=REPO, retries=3)


def setup_uncrtaints():
    """Клон UnCRtainTS, залежності й ваги noSAR_1 - так само, як у colab/uncrtaints_minimal.py."""
    import torch
    if not os.path.isdir(f"{UNCRT_DIR}/.git"):
        run(f"git clone --depth 1 https://github.com/PatrickTUM/UnCRtainTS.git {UNCRT_DIR}")
    if not os.path.exists(f"{UNCRT_DIR}/.deps_ok"):
        run("sed -E 's/[~=<>!].*$//' requirements.txt | "
            "grep -vE \"^(torch|torchvision|torch_scatter|torchgeometry)$\" > requirements_colab.txt", cwd=UNCRT_DIR)
        run("pip install -q -r requirements_colab.txt", cwd=UNCRT_DIR)
        cuda_tag = ("+cu" + torch.version.cuda.replace(".", "")) if torch.version.cuda else "+cpu"
        wheel_url = f"https://data.pyg.org/whl/torch-{torch.__version__.split('+')[0]}{cuda_tag}.html"
        run(f"pip install -q torch_scatter --no-deps -f {wheel_url}", cwd=UNCRT_DIR, check=False)
        run("pip install -q torchgeometry --no-deps", cwd=UNCRT_DIR, check=False)
        open(f"{UNCRT_DIR}/.deps_ok", "w").close()
    wdir = f"{UNCRT_WEIGHTS}/{UNCRT_EXPERIMENT}"
    if os.path.exists(f"{wdir}/conf.json"):
        print("ваги UnCRtainTS вже є - пропускаю", flush=True)
        return
    import requests
    os.makedirs(wdir, exist_ok=True)
    listing = requests.get("https://api.pcloud.com/showpublink", params={"code": PCLOUD_CODE}).json()
    folder = next(f for f in listing["metadata"]["contents"] if f["name"] == UNCRT_EXPERIMENT)
    for item in folder["contents"]:
        dl = requests.get("https://api.pcloud.com/getpublinkdownload",
                          params={"code": PCLOUD_CODE, "fileid": item["fileid"]}).json()
        run(f'curl -sfL -o {wdir}/{item["name"]} "https://{dl["hosts"][0]}{dl["path"]}"', retries=3)
    run(f"ls -la {wdir}")


def main():
    which = set(sys.argv[1:]) or {"A", "B"}
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token:
        sys.exit("GITHUB_TOKEN відсутній - встанови os.environ['GITHUB_TOKEN'] у клітинці ноутбука")
    check_token(token)
    remote = f"https://x-access-token:{token}@github.com/yankee-dail/dissertation-ndvi.git"

    if os.path.exists(REPO) and not os.path.isdir(f"{REPO}/.git"):
        os.rename(REPO, f"{REPO}_old_{int(time.time())}")
    if not os.path.isdir(f"{REPO}/.git"):
        run(f"git clone {remote} {REPO}")
    run("git fetch origin", cwd=REPO)
    if run(f"git rev-parse --verify origin/{BRANCH}", cwd=REPO, check=False) == 0:
        run(f"git checkout -B {BRANCH} origin/{BRANCH}", cwd=REPO)
    else:
        run(f"git checkout -B {BRANCH} origin/{BASE}", cwd=REPO)
    for f in ("scripts/conformal_unnormalized.py", "scripts/uncrtaints_protocol_factors.py"):
        if not os.path.exists(f"{REPO}/{f}"):
            sys.exit(f"{f} немає в гілці {BASE} - спершу закоміть і запуш його з Mac")

    import torch
    print(f"CUDA: {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        sys.exit("Немає GPU - Runtime -> Change runtime type -> T4 GPU")

    raw = f"{REPO}/data/raw"
    os.makedirs(raw, exist_ok=True)
    for name, sha in ARCHIVES.items():
        if os.path.isdir(f"{raw}/{name}"):
            print(f"{name} вже розпаковано - пропускаю")
            continue
        run(f'curl --fail --silent --show-error -o {name}.tar.gz "ftp://m1659251:m1659251@dataserv.ub.tum.de/{name}.tar.gz"',
            cwd=raw, retries=6)
        run(f'echo "{sha}  {name}.tar.gz" | shasum -a 512 -c -', cwd=raw)
        run(f"tar -xzf {name}.tar.gz && rm {name}.tar.gz", cwd=raw)
    run("df -h /content")

    # === A. Конформний базовий метод без σ: по одному seed, коміт після кожного ===
    if "A" in which:
        for seed in SEEDS:
            if os.path.exists(f"{REPO}/{OUT_A}/seed{seed}.json"):
                print(f"A, seed {seed}: вже є - пропускаю", flush=True)
                continue
            run(f"python scripts/conformal_unnormalized.py --root data/raw --seeds {seed} --out {OUT_A}", cwd=REPO)
            commit_push([OUT_A], f"IJC review: unnormalized conformal baseline, seed {seed}", remote)
        run(f"python scripts/conformal_unnormalized.py --root data/raw --seeds {' '.join(map(str, SEEDS))} --out {OUT_A}",
            cwd=REPO)
        commit_push([OUT_A], "IJC review: unnormalized conformal baseline, summary", remote)

    # === B. UnCRtainTS: ціль × вхід × маска; коміт після кожної конфігурації ===
    if "B" in which:
        setup_uncrtaints()
        base = (f"python scripts/uncrtaints_protocol_factors.py --root data/raw --uncrt-dir {UNCRT_DIR} "
                f"--weights {UNCRT_WEIGHTS} --experiment {UNCRT_EXPERIMENT} --out {OUT_B}")
        for i in range(1, len(SEEDS) + 1):  # кожен виклик дораховує ще один seed (кеш у JSON)
            run(f"{base} --seeds {' '.join(map(str, SEEDS[:i]))}", cwd=REPO)
            commit_push([OUT_B], f"IJC review: UnCRtainTS protocol factors, seeds 0-{SEEDS[i - 1]}", remote)

    print("Готово. Результати в гілці", BRANCH, "- зроби pull request або merge вручну.")


if __name__ == "__main__":
    main()
