# Дисертація: оцінювання стану посівів за хмарності

Робочі матеріали до дисертаційного дослідження з реконструкції NDVI/NDRE за тривалої
хмарності (фенологічно та агрометеорологічно обмежені нейромережеві моделі мультимодальних
даних ДЗЗ). Концепція роботи та план - у записах дисертанта; тут - код кроку 1
("чесна база") та експортер даних.

## Структура

- `scripts/eval_protocol.py` - протокол оцінювання: метрики (RMSE, MAE, SSIM, SAM),
  три базові методи (`least_cloudy_raw`, `least_cloudy_strict`, `linear_interp`),
  детекція ризику витоку цілі у вхід, парний bootstrap. Самоперевірка: `--selftest`.
- `scripts/sen12mscrts_to_npz.py` - експортер офіційного датасету SEN12MS-CR-TS
  у формат `.npz`, який читає `eval_protocol.py`.
- `data/`, `results/` - локальні артефакти (не в git; великі й специфічні для машини).

## Встановлення

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scikit-image rasterio natsort tqdm
```

## Крок 1: самоперевірка на синтетичних даних

```bash
python scripts/eval_protocol.py --selftest
```

## Реальні дані у вільному доступі

### SEN12MS-CR-TS (Ebel et al., 2022, IEEE TGRS)

Часові ряди Sentinel-1/2 з хмарними й безхмарними оптичними знімками, глобальний розподіл.
Ліцензія CC BY 4.0.

- Код і README: https://github.com/PatrickTUM/SEN12MS-CR-TS
- Train split (MediaTUM, ~151 ГБ): https://mediatum.ub.tum.de/1639953
- Test split (MediaTUM): https://mediatum.ub.tum.de/1659251
- Завантаження одним скриптом: `util/dl_data.sh` з репозиторію, або вручну:

  ```bash
  wget "ftp://m1639953:m1639953@dataserv.ub.tum.de/s1_africa.tar.gz"
  rsync -chavzP --stats rsync://m1639953@dataserv.ub.tum.de/m1639953/ .   # train
  rsync -chavzP --stats rsync://m1659251@dataserv.ub.tum.de/m1659251/ .  # test
  find . -name '*.tar.gz' -exec tar -xzvf {} \;
  rsync -a */* .   # злиття підкаталогів у структуру, яку очікує код
  ```

- Структура після злиття (підтверджено з коду `data/dataLoader.py`):

  ```
  <root>/ROIs<seed>/<roi>/S1/<tdx>/*.tif   # tdx = 0..29 - часова точка
  <root>/ROIs<seed>/<roi>/S2/<tdx>/*.tif
  ```

- Офіційний холдаут-набір для відтворюваного бенчмарку (фіксовані індекси
  вхід/ціль) - окремий `.npy` через pCloud-посилання в README репозиторію,
  завантажується прапорцем `--import_data_path`.
- Експорт у формат цього проєкту:

  ```bash
  python scripts/sen12mscrts_to_npz.py --root /path/to/SEN12MSCRTS --split test \
      --out data/sen12mscrts_test --max-patches-per-roi 5
  python scripts/eval_protocol.py --data data/sen12mscrts_test --out results/sen12mscrts_test
  ```

### AllClear (NeurIPS 2024, Cornell/Columbia)

4 млн зображень, 23 742 ROI за 2022 рік, Sentinel-1/2 + Landsat 8/9, хмарні маски й
land cover.

- Проєкт: https://allclear.cs.cornell.edu/
- Код і завантаження повного набору: https://github.com/Zhou-Hangyu/allclear

  ```bash
  git clone https://github.com/Zhou-Hangyu/allclear.git
  cd allclear && git submodule update --init --recursive
  python download.py
  ```

- Тестовий піднабір (один семпл на ROI, 23 ГБ) без клонування репозиторію:
  https://allclear.cs.cornell.edu/dataset/allclear_test_proi1_v1.zip
  (+ метадані: https://allclear.cs.cornell.edu/dataset/s2p_tx3_test_3k_1proi_v1.json)

## Відомий момент, який варто перевірити на реальних даних

У офіційному завантажувачі SEN12MS-CR-TS (режим `cloudy_cloudfree`, параметри за
замовчуванням `min_cov=0.0, max_cov=1.0`) ціль обирається як найменш хмарний кадр
серії (`cloudless_idx = argsort(coverage)[0]`), а вхідні кадри беруться як перші
`n_input_samples` кадрів у часовому порядку - без явного виключення `cloudless_idx`.
Це означає, що кадр-ціль може опинитися серед вхідних, якщо він рано в часовому
ряду. `least_cloudy_raw` в `eval_protocol.py` відтворює цей ефект; `least_cloudy_strict`
і `linear_interp` явно виключають цільовий кадр. Різниця RMSE між `raw` і
`leak_free`-підвибіркою - це міра завищення базового методу в літературі.

## Reproducing the IJC paper (leakage-free evaluation of cloud gap reconstruction)

All numbers in the paper come from the scripts below; results are stored as JSON in `results/`.
GPU runs were made in Google Colab with the drivers in `colab/`, which commit their results back to this repository.

| Paper item | Script | Results |
|---|---|---|
| Table 1, site roles; variogram radius | `scripts/variogram_blocks.py` | `results/variogram_blocks/` |
| Table 2, leakage and target rule | `scripts/leakage_full.py` | `results/leakage_full/` |
| Table 3, validation schemes (CPU prototype) | `scripts/train_step2.py` | `results/step2_1roi_v2/`, `results/step2_3roi_v2/`, `results/step2_final/` |
| Table 4, all baselines on america/132 (GPU, 5 seeds) | `scripts/train_step2.py`, `scripts/validation_extras.py`, `colab/step2_interp_gpu.py` | `results/step2_interp_gpu_256_seed*/`, `results/validation_extras/` |
| Table 4 and Section 3.4, UnCRtainTS under our protocol | `scripts/uncrtaints_ourprotocol.py` | `results/uncrtaints_ourprotocol/` |
| Table 5, UnCRtainTS: target rule x input frames x cloud mask; official test script | `scripts/uncrtaints_protocol_factors.py`, `colab/ijc_review_experiments.py` (B, C) | `results/ijc_review/uncrtaints_factors/`, `results/ijc_review/uncrtaints_official/` |
| Table 6, transfer to unseen sites and ensemble | `scripts/multi_roi_eval.py`, `scripts/multi_roi_ensemble.py`, `colab/monograph_d_multiroi.py`, `colab/monograph_d2_ensemble.py` | `results/multi_roi/`, `results/multi_roi_ens/` |
| Section 3.6, split conformal calibration | `scripts/train_step2_uncertainty.py`, `scripts/validation_extras.py`, `scripts/calib_diagnostics.py` | `results/uncertainty_gpu_256_seed*/`, `results/validation_extras/`, `results/calib_diagnostics/` |
| Section 3.6, constant-width conformal baseline | `scripts/conformal_unnormalized.py`, `colab/ijc_review_experiments.py` (A) | `results/ijc_review/conformal_unnormalized/` |
| Section 3.2, gain by gap length | `scripts/stratify_by_gap.py` | `results/stratify_by_gap*/` |
| Table 7, negative results | `scripts/train_step2.py` (S1, phenology penalty, ERA5), `colab/monograph_a0_zeroinit.py` | `results/ablation_s1/`, `results/phen_*`, `results/era5_phen_full*/`, `results/stratify_by_gap*/` |

Data: the official test split of SEN12MS-CR-TS (see above); site roles are listed in Table 1 of the paper.

## Reproducing the EEET paper (calibrated uncertainty for daily crop monitoring)

| Paper item | Script | Results |
|---|---|---|
| Table 1, Table S1, SEN12MS-CR-TS roles | `scripts/variogram_blocks.py` | `results/variogram_blocks/` |
| Reconstruction and its calibration (Results, first section) | `scripts/validation_extras.py`, `scripts/calib_diagnostics.py`, `scripts/multi_roi_eval.py`, `scripts/multi_roi_ensemble.py`, `scripts/uncrtaints_ourprotocol.py` | `results/validation_extras/`, `results/calib_diagnostics/`, `results/multi_roi*/`, `results/uncrtaints_ourprotocol/` |
| Figure S1, example maps | `scripts/example_maps.py`, `colab/ijc_review_experiments.py` (D) | `results/eeet_revision/example_maps.npz` |
| Table S2, L2A zones and scenes | `scripts/fetch_s2_l2a.py` | `data/l2a/*/manifest.json` |
| Causal forecast, synthetic stress (L2A) | `scripts/train_step2.py`, `scripts/l2a_ndre_paired.py`, `scripts/summarize_l2a.py` | `results/l2a_*`, `results/l2a_report*.md` |
| Hail check | `scripts/hail_validation.py` | `results/hail_validation/` |
| Table 2, Table S3, camera fusion | `scripts/phenocam_s2.py`, `scripts/phenocam_analysis.py` | `results/phenocam/`, `results/phenocam_gcc/` |
| Camera events, real NDVI drops | `scripts/phenocam_events.py`, `scripts/real_events.py` | `results/phenocam_events/`, `results/real_events/` |
| Tables 3 and 4, Table S4, Figure 2, daily field state in Poltava | `scripts/field_state.py` (`--qc results/data_audit/summary.json` for the QC variant) | `results/field_state_poltava/`, `results/field_state_poltava_qc/` |
| Scene quality audit | `scripts/data_audit.py` | `results/data_audit/` |
| Table 5 and bootstrap intervals for Poltava | `scripts/field_state_bootstrap.py` | `results/eeet_revision/poltava_dependence.json` |
