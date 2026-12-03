#!/usr/bin/env python3
"""
Рецензія IJC, п. 2: розкласти «RMSE 0,0236 проти 0,0465» UnCRtainTS на три чинники.

Ті самі ваги (noSAR_1), ті самі фрагменти america/132, що й у uncrtaints_ourprotocol.py.
Повний факторний план 2 × 2 × 2:
  ціль  - least_cloudy (найменш хмарний кадр ряду, як завантажувач SEN12MS-CR-TS за замовчуванням)
          або random_clean (випадковий кадр із хмарністю ≤ 0,3, як у статті; seed 0-4);
  вхід  - first (перші input_t кадрів ряду в часі, ціль НЕ виключено - як завантажувач за замовчуванням)
          або nearest (input_t найближчих до цілі кадрів, ціль і кадри того самого дня виключено);
  маска - метрики за всіма пікселями або лише за чистими пікселями цілі (cloud < CLEAN_PIXEL_THRESH).

Маска не потребує окремого прогону: обидва варіанти рахуються з того самого передбачення.
Для least_cloudy ціль від seed не залежить, тому вона рахується один раз (seed 0).

Що перевірити в результаті:
  - least_cloudy + first + без маски має бути близько до 0,0236 (REPORT §13.3); якщо ні -
    налаштування test_reconstruct.py відрізнялись ще чимось, і це треба записати;
  - random_clean + nearest + маска має бути близько до 0,0465 (uncrtaints_ourprotocol, табл. 4);
  - target_in_input показує, у скількох фрагментах вхід містив саму ціль (витік).

Чинники оцінюються парно на тих самих фрагментах:
  маска  - masked − unmasked за тієї самої цілі й входу;
  вхід   - nearest − first за тієї самої цілі (і маски);
  ціль   - random_clean − least_cloudy за того самого входу (і маски), парно за фрагментом.

    python scripts/uncrtaints_protocol_factors.py --root data/raw \
        --uncrt-dir /content/UnCRtainTS --weights /content/UnCRtainTS/results \
        --seeds 0 1 2 3 4 --out results/ijc_review/uncrtaints_factors
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_step2 import build_dataset
from eval_protocol import rmse, mae, sam_degrees, ssim_score, bootstrap_diff_ci, CLEAN_PIXEL_THRESH
from validation_extras import TEST_ROI
from uncrtaints_ourprotocol import load_uncrtaints, predict_uncrtaints, input_frames

TARGETS = {"least_cloudy": "argmin", "random_clean": "random_clean"}
INPUTS = ("first", "nearest")


def first_frames(pick, n_in):
    """Перші n_in кадрів ряду в хронологічному порядку, без виключення цілі."""
    order = np.argsort(pick["t_days"], kind="stable")
    return sorted(order[:n_in].tolist(), key=lambda t: pick["t_days"][t])


def metrics(pred, target, mask):
    return {"rmse": rmse(pred, target, mask), "mae": mae(pred, target, mask),
            "sam_deg": sam_degrees(pred, target, mask)}


def run_target(target_name, seed, model, args, device):
    ds = build_dataset(args.root, [args.test_roi], args.img_size, TARGETS[target_name], 0.3, seed,
                       max_patches_per_roi=args.max_patches, ref_mode="linear_interp",
                       ref_cache_dir=args.ref_cache_dir)
    rows = []
    for i in range(len(ds)):
        pick = ds.pick(i)
        frames, clouds = ds.full_series(i)
        tgt = pick["target_idx"]
        target, tcloud = frames[tgt], clouds[tgt]
        mask = tcloud < CLEAN_PIXEL_THRESH
        frac = clouds.reshape(len(clouds), -1).mean(1)
        rec = {"patch": int(ds.pdx(i)), "target_idx": int(tgt), "target_cloud": float(frac[tgt]),
               "clean_frac": float(mask.mean()),
               "least_cloudy_is_target": bool(int(np.argmin(frac)) == tgt)}
        for inp in INPUTS:
            idx = first_frames(pick, args.input_t) if inp == "first" else input_frames(pick, args.input_t)
            mu, _ = predict_uncrtaints(model, frames, clouds, pick["t_days"], idx, device)
            rec[inp] = {"input_idx": [int(t) for t in idx], "target_in_input": bool(tgt in idx),
                        "unmasked": metrics(mu, target, None), "masked": metrics(mu, target, mask),
                        "ssim": ssim_score(mu, target)}
        rows.append(rec)
    return rows


def mean_of(rows, path):
    vals = []
    for r in rows:
        v = r
        for k in path:
            v = v[k]
        vals.append(v)
    v = np.array(vals, dtype=float)
    return float(np.nanmean(v))


def get(rows, path):
    out = []
    for r in rows:
        v = r
        for k in path:
            v = v[k]
        out.append(v)
    return np.array(out, dtype=float)


def summarize(rows_lc, rows_rc):
    """rows_lc: least_cloudy (seed 0); rows_rc: {seed: rows} для random_clean."""
    cells = {}
    for tname, runs in (("least_cloudy", {0: rows_lc}), ("random_clean", rows_rc)):
        for inp in INPUTS:
            for msk in ("unmasked", "masked"):
                per_seed = [mean_of(r, [inp, msk, "rmse"]) for r in runs.values()]
                cells[f"{tname}|{inp}|{msk}"] = {
                    "rmse_mean": float(np.mean(per_seed)),
                    "rmse_sd_over_seeds": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                    "sam_mean": float(np.mean([mean_of(r, [inp, msk, "sam_deg"]) for r in runs.values()])),
                    "target_in_input_frac": float(np.mean([mean_of(r, [inp, "target_in_input"]) for r in runs.values()])),
                }
    # парні ефекти по seed (random_clean) і для least_cloudy
    effects = {}
    for sd, rc in rows_rc.items():
        e = {}
        for tname, rows in (("least_cloudy", rows_lc), ("random_clean", rc)):
            for inp in INPUTS:
                e[f"mask|{tname}|{inp}"] = bootstrap_diff_ci(get(rows, [inp, "masked", "rmse"]),
                                                             get(rows, [inp, "unmasked", "rmse"]))
            for msk in ("unmasked", "masked"):
                e[f"input(nearest-first)|{tname}|{msk}"] = bootstrap_diff_ci(get(rows, ["nearest", msk, "rmse"]),
                                                                             get(rows, ["first", msk, "rmse"]))
        assert [r["patch"] for r in rows_lc] == [r["patch"] for r in rc], "різні фрагменти - парність порушена"
        for inp in INPUTS:
            for msk in ("unmasked", "masked"):
                e[f"target(random-least)|{inp}|{msk}"] = bootstrap_diff_ci(get(rc, [inp, msk, "rmse"]),
                                                                           get(rows_lc, [inp, msk, "rmse"]))
        effects[str(sd)] = e
    return {"cells": cells, "paired_effects_rmse": effects,
            "note": "least_cloudy рахується один раз (seed 0); ефекти маски й входу для нього однакові в усіх seed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--uncrt-dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--experiment", default="noSAR_1")
    ap.add_argument("--test-roi", default=TEST_ROI)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--input-t", type=int, default=3)
    ap.add_argument("--ref-cache-dir", default="data/ref_cache")
    ap.add_argument("--max-patches", type=int, default=None, help="лише для швидкої перевірки")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_uncrtaints(args.uncrt_dir, args.weights, args.experiment, device)
    if getattr(cfg, "use_sar", False):
        sys.exit("Ця конфігурація вимагає SAR-входу - візьми noSAR_* ваги")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def cached(name, fn):
        f = out / f"{name}.json"
        if f.exists():
            print(f"{name}: вже є", flush=True)
            return json.loads(f.read_text())
        rows = fn()
        f.write_text(json.dumps(rows, indent=1))
        for inp in INPUTS:
            print(f"{name} {inp}: RMSE без маски {mean_of(rows, [inp, 'unmasked', 'rmse']):.4f}, "
                  f"з маскою {mean_of(rows, [inp, 'masked', 'rmse']):.4f}, "
                  f"ціль у вході {100 * mean_of(rows, [inp, 'target_in_input']):.1f} %", flush=True)
        return rows

    rows_lc = cached("least_cloudy_seed0", lambda: run_target("least_cloudy", 0, model, args, device))
    rows_rc = {}
    for sd in args.seeds:
        rows_rc[sd] = cached(f"random_clean_seed{sd}", lambda sd=sd: run_target("random_clean", sd, model, args, device))
    s = summarize(rows_lc, rows_rc)
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
    for k, v in s["cells"].items():
        print(f"{k:40s} RMSE {v['rmse_mean']:.4f} ± {v['rmse_sd_over_seeds']:.4f}, "
              f"ціль у вході {100 * v['target_in_input_frac']:.1f} %", flush=True)


if __name__ == "__main__":
    main()
