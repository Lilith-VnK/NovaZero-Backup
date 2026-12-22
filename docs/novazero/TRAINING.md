# NovaZero Training Pipeline

This document summarizes how NovaZero neural models are trained, with the Phase 15 E3
model used by the stable release `NovaZero4_GMStyle` as the concrete example. Commands
and paths were taken from the repository's Phase 15 tooling and artifacts.

## Tooling

| File | Purpose |
|---|---|
| `experimental/phase15/tools/features15.py` | Feature extraction and cached feature matrices (legacy, shared, shared_mirror) |
| `experimental/phase15/tools/train15.py` | Config-driven PyTorch trainer and `NZ15NNU1` exporter |
| `experimental/phase15/tools/run_campaign.py` | Resumable sequential training campaign runner |
| `configs/phase15_*.yaml` | Candidate training configs |
| `artifacts/phase15/models/<name>/model_card.json` | Per-model metadata, metrics, hashes |

The Phase 14 pipeline (`experimental/phase14/tools/train14.py`) remains the reference
for the earlier clean retrains; Phase 15 extends it with shared-perspective input
layouts, selectable activations, optional phase re-weighting, and 40-epoch cosine
schedules.

## Training data and provenance

| Dataset | Rows | SHA-256 | Source |
|---|---:|---|---|
| `artifacts/phase14/datasets/sf12_wdl/train.npz` | 734,709 | `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b` | Derived from `artifacts/phase13/datasets/expanded_sf10/train.npz` (sha256 `2bac6c6e39d9fec9ad2215b028249eb9d4e5dd52a534c9e5f9e0f6c7d0949414`), relabeled with Stockfish 19 at depth 12 plus WDL |
| `artifacts/phase14/datasets/frozen_deep/val.npz` | 18,871 | `c9dae1cc1e7ddc69225905738fd6bd9c173bd3792263524309aafc04afbdb897` | Frozen validation set |
| `artifacts/phase14/datasets/frozen_deep/test_v4.npz` | 7,064 | (manifested under `artifacts/phase14/datasets/frozen_deep/`) | Frozen test set |
| `artifacts/phase14/datasets/frozen_deep/test_b3.npz` | 7,774 | (manifested) | Frozen test set |
| `artifacts/phase14/datasets/frozen_deep/test_b4_clean.npz` | 8,510 | (manifested) | Frozen test set with Phase 12 leakage rows removed |

Details and hashes are recorded in `artifacts/phase14/datasets/sf12_wdl/train_manifest.json`
and `artifacts/phase14/datasets/frozen_deep/`. Phase 14's leakage audit
(`artifacts/phase14/preservation/leakage_audit.json`) reports zero overlap between the
734,709-row training set and `val`, `test_v4`, `test_b3`, and `test_b4_clean`.

Position representation: each dataset row stores a FEN, a centipawn target (`cp`), a
WDL label, and a game phase (opening/middlegame/endgame). Features are extracted from
the FEN by `features15.py` and cached as `.npy` matrices under `artifacts/phase15/features/`
(the production model's cache file is `shared_mirror_...npy`; feature caches are
reproducible intermediates and are not part of the release package).

## Objective and optimization

`train15.py` minimizes a smooth L1 (Huber) loss against the clipped centipawn target:

- Targets are clipped to `clip_cp = 2000` and scaled by `1/100`; the model output is
  scaled by `out_scale = 100` at export.
- `Huber beta = 2.0`, AdamW optimizer, weight decay `1e-5`, cosine learning-rate
  annealing, batch size 4096.
- Optional WDL auxiliary head (`wdl_weight`); Phase 15 E3 uses `wdl_weight = 0.0`.
- Optional per-phase weighting (`phase_weights`); E3 uses the defaults `[1, 1, 1]`.
- Checkpoints are evaluated on the validation set each epoch; the best-epoch weights
  are exported when `nnue.nz15` is written, and the model card records metrics and
  hashes.

### Phase 15 E3 configuration

Config: `configs/phase15_e3_h128_shared_mirror_relu_e40.yaml`.

| Parameter | Value |
|---|---|
| Model name | `phase15_e3_h128_shared_mirror_relu_e40` |
| Layout | `shared_mirror` (864 inputs) |
| Activation | ReLU |
| Hidden layers | H128 / H2=32 |
| Parameters | 114,881 |
| Train rows | 734,709 (`artifacts/phase14/datasets/sf12_wdl/train.npz`) |
| Validation rows | 18,871 (`artifacts/phase14/datasets/frozen_deep/val.npz`) |
| Epochs | 40 (best epoch 18 recorded in the model card) |
| Batch size | 4096 |
| Learning rate | 0.002 cosine to 0.00005 |
| Weight decay | 1e-5 |
| Loss | Smooth L1, beta 2.0 |
| Gradient clipping | 5.0 |
| Seed | 15 |
| Threads | 2 |
| Target clip | ±2000 cp |
| Export | `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15` |
| Model SHA-256 | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` |

E3 validation metrics recorded in the model card: MAE 142.47 cp, RMSE 246.51 cp,
bias −8.82 cp, Pearson 0.6768, sign accuracy 0.7326 over 18,871 rows. Phase breakdown:
opening 4,340 rows MAE 61.34 cp, middlegame 8,551 rows MAE 158.69 cp, endgame 5,980
rows MAE 178.15 cp.

## Phase 15 campaign (E1–E7)

All seven candidates were trained for 40 epochs on the same clean dataset. Candidate
differences and outcomes (from `docs/novazero/phase15/PHASE15_RESULTS.md`):

| Candidate | Layout / activation | Hidden | Test b4 MAE (cp) | Performance budget | Status |
|---|---|---|---:|---|---|
| E1 | legacy / ReLU | H128 | 144.23 | pass | kept as control |
| E2 | shared / ReLU | H128 | 137.84 | pass | control for mirroring |
| E3 | shared_mirror / ReLU | H128 | 135.38 | pass | **selected** |
| E4 | shared_mirror / SCReLU | H128 | 135.09 | fail (depth 5.53 < 5.6) | not selected |
| E5 | shared_mirror / SCReLU | H256 | 133.61 | fail (NPS 491,803 < 866,309) | not selected |
| E6 | shared_mirror / SCReLU, endgame weight 2× | H128 | 134.44 | fail (NPS 708,661) | not selected |
| E7 | shared_mirror / CReLU | H128 | 135.05 | fail (NPS 769,230) | not selected |

E1 was trained separately via `configs/phase15_h128_legacy_e40.yaml` and the campaign
runner; configs for E2–E5 are under `configs/phase15_*`; E6/E7 configs are recorded in
their model cards (`config_path` fields). The selected E3 model was promoted to the
stable release after the gate in `release/NovaZero4_GMStyle/tools/verify_release.py`
passed; the historical pre-promotion decision text is in
`docs/novazero/phase15/PHASE15_FINAL_REPORT.md`.

## Reproducing training and evaluation

From the repository root (Python 3.11, CPU):

```bash
python3 -m experimental.phase15.tools.run_campaign \
    configs/phase15_h128_legacy_e40.yaml
python3 -m experimental.phase15.tools.run_campaign \
    configs/phase15_e2_h128_shared_relu_e40.yaml \
    configs/phase15_e3_h128_shared_mirror_relu_e40.yaml \
    configs/phase15_e4_h128_shared_mirror_screlu_e40.yaml \
    configs/phase15_e5_h256_shared_mirror_screlu_e40.yaml
```

The runner is resumable at candidate granularity: a candidate whose output directory
already contains `model_card.json` is skipped. Individual candidates can also be
trained with `python3 -m experimental.phase15.tools.train15 --config <yaml>`
(supports `--resume`, `--epochs`, `--max-rows`).

Offline evaluation, frozen-benchmark evaluation, and the performance budget are run
with `experimental/phase15/tools/evaluate_candidates15.py`; match protocols and
results are documented in [`docs/novazero/BENCHMARKS.md`](BENCHMARKS.md).
