#!/usr/bin/env python3
"""
Рецензія EEET: приклади карт для двох фрагментів тестової ділянки america/132 (без нового навчання).

Пара моделей, як у статті: μ - step2_interp_gpu_256_seed{seed} (y_ref = лінійна інтерполяція),
σ - uncertainty_gpu_256_seed{seed}; q для 90 % - з results/calib_diagnostics/seed{seed}.json (калібрування asiaEast/139).
Для кожного фрагмента тесту рахується RMSE моделі за чистими пікселями цілі; зберігаються два фрагменти
(медіанний і 75-й процентиль RMSE): RGB найближчого (хмарного) кадру, інтерполяції, реконструкції й цілі,
карта |похибки| (середнє за 13 каналами), карта півширини 90 % інтервалу q·σ (середнє за каналами) і маска хмар цілі.

    python scripts/example_maps.py --root data/raw --seed 0 --out results/eeet_revision/example_maps.npz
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
from validation_extras import predict, TEST_ROI

RGB = (3, 2, 1)  # B4, B3, B2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--ref-cache-dir", default="data/ref_cache")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    step2 = ResidualUNet(n_input_channels(), n_bands()).to(dev)
    step2.load_state_dict(torch.load(f"results/step2_interp_gpu_256_seed{a.seed}/model.pt", map_location=dev))
    unc = ResidualUNetUncertainty(n_input_channels(), n_bands()).to(dev)
    unc.load_state_dict(torch.load(f"results/uncertainty_gpu_256_seed{a.seed}/model.pt", map_location=dev))
    step2.eval(), unc.eval()
    q = json.loads(Path(f"results/calib_diagnostics/seed{a.seed}.json").read_text())["q"]["0.1"]
    common = dict(img_size=a.img_size, target_mode="random_clean", target_max_cloud=0.3, seed=a.seed,
                  ref_cache_dir=a.ref_cache_dir)
    ds = build_dataset(a.root, [TEST_ROI], ref_mode="linear_interp", **common)
    ds_u = build_dataset(a.root, [TEST_ROI], ref_mode="prior_clean", **common)
    rm = []
    for i in range(len(ds)):
        _, t, tc, mu, _, _ = predict(step2, unc, ds, ds_u, i, dev)
        m = np.broadcast_to(tc < CLEAN_PIXEL_THRESH, t.shape)
        rm.append(float(np.sqrt(np.mean((t - mu)[m] ** 2))) if m.any() else np.nan)
    rm = np.array(rm)
    order = np.argsort(np.where(np.isnan(rm), np.inf, rm))
    n_ok = int(np.isfinite(rm).sum())
    picks = [int(order[n_ok // 2]), int(order[int(n_ok * 0.75)])]
    out = {"q": q, "rmse_all": rm, "picks": np.array(picks)}
    for k, i in enumerate(picks):
        y_ref, t, tc, mu, _, sigma = predict(step2, unc, ds, ds_u, i, dev)
        pick = ds.pick(i)
        frames, clouds = ds.full_series(i)
        near = frames[pick["near_idx"]]
        out[f"p{k}_near_rgb"] = near[list(RGB)].astype(np.float16)
        out[f"p{k}_near_cloud"] = clouds[pick["near_idx"]].astype(np.float16)
        out[f"p{k}_ref_rgb"] = y_ref[list(RGB)].astype(np.float16)
        out[f"p{k}_recon_rgb"] = mu[list(RGB)].astype(np.float16)
        out[f"p{k}_target_rgb"] = t[list(RGB)].astype(np.float16)
        out[f"p{k}_abs_err"] = np.abs(t - mu).mean(0).astype(np.float16)
        out[f"p{k}_halfwidth"] = (q * sigma).mean(0).astype(np.float16)
        out[f"p{k}_target_clean"] = (tc < CLEAN_PIXEL_THRESH)
        out[f"p{k}_info"] = np.array([i, rm[i], pick["t_days"][pick["target_idx"]] - pick["t_days"][pick["near_idx"]]])
        print(f"patch {i}: RMSE {rm[i]:.4f}, near frame offset {out[f'p{k}_info'][2]:.0f} d", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("saved", a.out, "median RMSE over test patches", float(np.nanmedian(rm)))


if __name__ == "__main__":
    main()
