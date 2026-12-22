# Model card — NovaZero4_GMStyle (Phase 15 `phase15_e3`)

## Identity

| Field | Value |
|---|---|
| Stable release | `NovaZero4_GMStyle` |
| Release version | `4.0.0` |
| Source phase | Phase 15 |
| Source candidate | `phase15_e3` |
| Model artifact | `weights/nnue_phase15_e3_shared_mirror_h128.nz15` |
| Source checkpoint | `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15` |
| Model format | `NZ15NNU1` (format version 1, layout 2 = shared_mirror, activation 0 = ReLU) |
| SHA-256 | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` |
| File size | 459,560 bytes |
| Created (UTC) | 2026-12-22T02:21:15Z |

## Architecture

| Field | Value |
|---|---|
| Layout | `shared_mirror` |
| Input features | 864 shared features |
| Hidden layers | H128 / H2=32 |
| Activation | ReLU |
| Output scale | 100 cp |
| Parameters | 114,881 |

Parameter breakdown: `864*128 (110,592) + 128 (b0) + 128*32 (4,096) + 32 (b1) + 32 (w2) + 1 (b2) = 114,881`.

The model uses one shared feature embedding for both colors and mirrors the board horizontally
when the side-to-move king is on the e-h files, so each position maps into the same 864-feature
space from either perspective. See `docs/novazero/ARCHITECTURE.md` for the feature layout and
accumulator update rules.

## Evaluation metrics

Validation set `artifacts/phase14/datasets/frozen_deep/val.npz` (n=18,871; best epoch 18):

| Metric | Value |
|---|---|
| MAE (cp) | 142.47 |
| RMSE (cp) | 246.51 |
| Bias (cp) | -8.82 |
| Pearson r | 0.6768 |
| Sign accuracy | 0.7326 |

Held-out frozen tests (MAE in cp):

| Test set | n | MAE cp |
|---|---|---|
| `test_b4_clean` | 8,510 | 135.38 |
| `test_b3` | 7,774 | 130.42 |
| `test_v4` | 7,064 | 164.42 |

Frozen search benchmark (`artifacts/phase14/benchmarks/tactical_endgame_v1.json`, 1,131 positions,
6,000 nodes/move, child depth 14):

| Suite | n | Exact match | Top-3 match | Mean cp loss | Blunder >300 cp |
|---|---|---|---|---|---|
| Overall | 1,131 | 49.43% | 76.48% | 161.60 | 8.31% |
| Tactical | 683 | 61.20% | 84.19% | 203.23 | 9.96% |
| Endgame | 448 | 31.47% | 64.73% | 98.13 | 5.80% |

## Training configuration

| Field | Value |
|---|---|
| Train data | `artifacts/phase14/datasets/sf12_wdl/train.npz` (734,709 rows, SHA-256 `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b`) |
| Validation data | `artifacts/phase14/datasets/frozen_deep/val.npz` (18,871 rows, SHA-256 `c9dae1cc1e7ddc69225905738fd6bd9c173bd3792263524309aafc04afbdb897`) |
| Target | Stockfish 19 depth-12 centipawn label, clipped to ±2,000 cp |
| Test splits | `test_v4.npz`, `test_b3.npz`, `test_b4_clean.npz` under `artifacts/phase14/datasets/frozen_deep/` |
| Epochs | 40 (best epoch 18) |
| Batch size | 4,096 |
| Optimizer | AdamW |
| Learning rate | 0.002 maximum, cosine schedule to 0.00005 |
| Weight decay | 0.00001 |
| Loss | Smooth L1 (Huber beta 2.0) on cp/100 |
| WDL auxiliary weight | 0.0 |
| Gradient clipping | 5.0 |
| Seed | 15 |
| Threads | 2 |
| Config | `configs/phase15_e3_h128_shared_mirror_relu_e40.yaml` |
| Model card | `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/model_card.json` |

## Match results (internal engine Elo, not human-calibrated)

All matches: 400 games, 6,000 nodes/move, phase13_100 openings, seed 20261222, 0 forfeits,
0 illegal moves. Elo is computed from engine-vs-engine results only.

| Match | W-D-L | Score | Elo (95% CI) |
|---|---|---|---|
| E3 vs Phase 13 stable (same nz15 binary) | 230-64-106 | 65.50% | +95.2 [+62.6, +128.3] |
| E3 (nz15) vs Phase 13 stable (nz13 binary) | 266-34-100 | 70.75% | +140.0 [+105.1, +175.9] |
| E3 (nz15) vs clean Phase 14 E1 (nz14 binary) | 214-64-122 | 61.50% | +69.8 [+37.7, +102.3] |
| E3 vs clean Phase 14 E1 (same nz15 binary) | 210-60-130 | 60.00% | +61.0 [+29.0, +93.5] |
| E2 vs E3 (E3 perspective) | 210-58-132 | 59.75% | +59.8 [+27.6, +92.2] |

Time-control sanity checks (40 games each, same nz15 binary, E3 vs Phase 13 stable):
1+0 `21-9-10` +79.3 Elo [-19.0, +182.0] (inconclusive); 3+0 `30-4-6` +212.6 Elo
[+96.7, +344.4] (significant).
