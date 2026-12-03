#!/usr/bin/env python3
"""
Рецензія IJC, п. 5: чи дає σ щось понад інтервал сталої ширини?

Та сама пара, що й у статті (розд. 3.6) і results/validation_extras/interp_gpu_seed*:
μ - L1-модель з y_ref = лінійна інтерполяція (results/step2_interp_gpu_256_seed{seed}),
σ - модель правдоподібності (results/uncertainty_gpu_256_seed{seed}, y_ref = prior_clean).
Калібрування asiaEast/139, тест america/132, ціль random_clean, ті самі seed.

Два конформні методи на ОДНИХ І ТИХ САМИХ μ і пікселях:
  norm - нормований score |y − μ| / σ, інтервал μ ± q·σ (як у статті);
  abs  - звичайний score |y − μ|, інтервал μ ± q (стала ширина, без σ).

Для кожного α: покриття, середня ширина, блоковий бутстреп покриття (блок = фрагмент),
5-й і 95-й перцентилі покриття фрагментів, interval score (Winkler) і покриття за квінтилями
середньої σ фрагмента (де стала ширина недопокриває, а де переплачує).

Перевірка відтворюваності: для norm при α = 0.1 покриття й ширина мають збігтися з
coverage_l1_pair і mean_width_l1_pair у results/validation_extras/interp_gpu_seed{seed}/summary.json.

    python scripts/conformal_unnormalized.py --root data/raw --seeds 0 1 2 3 4 \
        --out results/ijc_review/conformal_unnormalized
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from sen12mscrts_dataset import n_bands, n_input_channels
from model import ResidualUNet, ResidualUNetUncertainty
from train_step2 import build_dataset
from eval_protocol import CLEAN_PIXEL_THRESH
from validation_extras import StreamingQuantile, predict, CALIB_ROI, TEST_ROI

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
METHODS = ("norm", "abs")


def run_seed(seed, args, device):
    step2 = ResidualUNet(n_input_channels(), n_bands()).to(device)
    step2.load_state_dict(torch.load(args.step2_model.format(seed=seed), map_location=device))
    unc = ResidualUNetUncertainty(n_input_channels(), n_bands()).to(device)
    unc.load_state_dict(torch.load(args.uncertainty_model.format(seed=seed), map_location=device))
    step2.eval(), unc.eval()
    common = dict(img_size=args.img_size, target_mode="random_clean", target_max_cloud=0.3, seed=seed,
                  ref_cache_dir=args.ref_cache_dir, max_patches_per_roi=args.max_patches)

    def pair(spec):
        return (build_dataset(args.root, [spec], ref_mode="linear_interp", **common),
                build_dataset(args.root, [spec], ref_mode="prior_clean", **common))

    # 1) калібрування: обидва score на тих самих чистих пікселях
    calib, calib_u = pair(args.calib_roi)
    sq = {m: StreamingQuantile() for m in METHODS}
    for i in range(len(calib)):
        _, t, tc, mu, _, sigma = predict(step2, unc, calib, calib_u, i, device)
        m = np.broadcast_to(tc < CLEAN_PIXEL_THRESH, t.shape)
        e = np.abs(t - mu)[m]
        sq["norm"].add(e / np.maximum(sigma, 1e-4)[m])
        sq["abs"].add(e)
    q = {m: {a: sq[m].conformal(a) for a in ALPHAS} for m in METHODS}

    # 2) тест: лічильники по фрагментах
    test, test_u = pair(args.test_roi)
    n = len(test)
    cov = {m: np.zeros((n, len(ALPHAS))) for m in METHODS}
    wid = {m: np.zeros((n, len(ALPHAS))) for m in METHODS}
    isc = {m: np.zeros((n, len(ALPHAS))) for m in METHODS}   # сума interval score
    tot = np.zeros(n)
    p_sigma = np.zeros(n)
    for i in range(n):
        _, t, tc, mu, _, sigma = predict(step2, unc, test, test_u, i, device)
        m = np.broadcast_to(tc < CLEAN_PIXEL_THRESH, t.shape)
        y, mu_m, s = t[m], mu[m], np.maximum(sigma, 1e-4)[m]
        tot[i] = y.size
        if y.size:
            p_sigma[i] = s.mean()
        for j, a in enumerate(ALPHAS):
            for meth, half in (("norm", q["norm"][a] * s), ("abs", np.full_like(s, q["abs"][a]))):
                lo, hi = mu_m - half, mu_m + half
                cov[meth][i, j] = np.count_nonzero((y >= lo) & (y <= hi))
                wid[meth][i, j] = float((hi - lo).sum())
                miss = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
                isc[meth][i, j] = float(((hi - lo) + (2 / a) * miss).sum())

    keep = tot > 0
    tot, p_sigma = tot[keep], p_sigma[keep]
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, len(tot), len(tot)) for _ in range(args.n_boot)]
    quint = np.quantile(p_sigma, [0.2, 0.4, 0.6, 0.8])
    strata = np.searchsorted(quint, p_sigma)

    out = {"seed": seed, "n_test_patches": int(keep.sum()), "n_calib_pixels": sq["norm"].n,
           "q": {m: {str(a): q[m][a] for a in ALPHAS} for m in METHODS}, "methods": {}}
    for meth in METHODS:
        c, w, s_ = cov[meth][keep], wid[meth][keep], isc[meth][keep]
        r = {}
        for j, a in enumerate(ALPHAS):
            boot = np.array([c[idx, j].sum() / tot[idx].sum() for idx in boot_idx])
            pp = c[:, j] / tot
            r[str(a)] = {
                "coverage": float(c[:, j].sum() / tot.sum()),
                "coverage_block_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "coverage_per_patch_p5_p95": [float(np.percentile(pp, 5)), float(np.percentile(pp, 95))],
                "mean_width": float(w[:, j].sum() / tot.sum()),
                "interval_score": float(s_[:, j].sum() / tot.sum()),
                "coverage_by_sigma_quintile": [float(c[strata == k, j].sum() / tot[strata == k].sum())
                                               for k in range(5)],
            }
        out["methods"][meth] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--calib-roi", default=CALIB_ROI)
    ap.add_argument("--test-roi", default=TEST_ROI)
    ap.add_argument("--step2-model", default="results/step2_interp_gpu_256_seed{seed}/model.pt")
    ap.add_argument("--uncertainty-model", default="results/uncertainty_gpu_256_seed{seed}/model.pt")
    ap.add_argument("--ref-cache-dir", default="data/ref_cache")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--max-patches", type=int, default=None, help="лише для швидкої перевірки")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        f = out / f"seed{seed}.json"
        if f.exists():
            print(f"seed {seed}: вже є", flush=True)
            continue
        s = run_seed(seed, args, device)
        ref = Path(f"results/validation_extras/interp_gpu_seed{seed}/summary.json")
        if ref.exists() and args.max_patches is None:
            r = json.loads(ref.read_text())
            s["check_vs_validation_extras"] = {
                "coverage_diff": s["methods"]["norm"]["0.1"]["coverage"] - r["coverage_l1_pair"],
                "width_diff": s["methods"]["norm"]["0.1"]["mean_width"] - r["mean_width_l1_pair"]}
        f.write_text(json.dumps(s, indent=2, ensure_ascii=False))
        a = s["methods"]
        print(f"seed {seed}, α=0,1: norm покриття {100 * a['norm']['0.1']['coverage']:.1f} %, ширина "
              f"{a['norm']['0.1']['mean_width']:.4f}, IS {a['norm']['0.1']['interval_score']:.4f} | abs покриття "
              f"{100 * a['abs']['0.1']['coverage']:.1f} %, ширина {a['abs']['0.1']['mean_width']:.4f}, IS "
              f"{a['abs']['0.1']['interval_score']:.4f} | перевірка {s.get('check_vs_validation_extras')}",
              flush=True)

    rows = [json.loads((out / f"seed{sd}.json").read_text()) for sd in args.seeds if (out / f"seed{sd}.json").exists()]
    if rows:
        summ = {}
        for meth in METHODS:
            summ[meth] = {}
            for a in ALPHAS:
                for k in ("coverage", "mean_width", "interval_score"):
                    v = np.array([r["methods"][meth][str(a)][k] for r in rows])
                    summ[meth].setdefault(str(a), {})[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
                qv = np.array([r["methods"][meth][str(a)]["coverage_by_sigma_quintile"] for r in rows])
                summ[meth][str(a)]["coverage_by_sigma_quintile_mean"] = qv.mean(0).tolist()
        (out / "summary.json").write_text(json.dumps({"seeds": [r["seed"] for r in rows], "mean_sd": summ},
                                                     indent=2, ensure_ascii=False))
        print("summary.json записано", flush=True)


if __name__ == "__main__":
    main()
