# Phase 12 — Dataset and Training Research

## Data construction

`experimental/phase12/tools/build_dataset.py` labelled every FEN with the repository
Stockfish binary `tools/stockfish/stockfish/stockfish-linux-x86-64-universal`
(sha256 recorded in the manifest), threads=1, depth 10, side-to-move perspective,
clipped to ±1500 cp, and a material-based phase label (0=opening, 1=middlegame,
2=endgame). 14 worker processes, 314.1 s wall time.

| split | rows | source |
| --- | ---: | --- |
| train | 407,451 | `union_v3` train |
| val | 18,871 | `union_v3` val |
| test_v4 | 7,064 | Phase 5 `data_gm_v4/test` |
| test_b3 | 7,774 | Phase 6 `gm_broadcast_v3/test` |
| test_b4 | 9,027 | Phase 7 `gm_broadcast_v4/test` |

Outputs: `artifacts/phase12/datasets/nnue_sf10/{train,val,test_v4,test_b3,test_b4}.npz`
plus `manifest.json` (provenance, per-split statistics, teacher hash) and
`data_audit.json`.

Leakage audit: train∩val = 0, train∩test_v4 = 0, train∩test_b3 = 0, **train∩test_b4 = 517**
(a pre-existing overlap between the frozen Phase 7 test set and `union_v3` train; left
unchanged and reported here rather than hidden).

Stockfish is used only as a labelling oracle; Maia is never used for data.

## Model and training

`experimental/phase12/tools/train.py`: 768 side-to-move piece-square features
(2 perspectives × 6 piece types × 64 squares) summed through an `EmbeddingBag`, bias,
unbounded ReLU, `Linear(H, 32)` ReLU, `Linear(32, 1)`, output in pawns ×100 = cp.
Smooth-L1 (Huber beta 2) on cp/100, AdamW lr 2e-3 cosine, batch 4096, weight decay 1e-5,
seed 12, 14 epochs max, best-val checkpoint. Variants: `main` (H=256, SF-cp target),
`h128` (H=128, SF-cp), `wdl_game` (H=256, target from game WDL via logistic conversion).

An early design clamped activations to [0,1], which saturated 89% of units
(val Pearson 0.05); it was replaced by unbounded ReLU. A second bug encoded both
perspectives while inference used side-to-move only, causing a feature mismatch; fixed in
`train.py`, `forward_numpy` and `native nnue.hpp`.

Exported weights (`artifacts/phase12/models/<variant>/nnue768_<variant>.nz12`) are a
binary format `NZ12NNUE` + int32 header + float32 tensors; `metrics.json`,
`model_card.json` and `metrics.jsonl` live beside them; combined registry at
`artifacts/phase12/models/experiment_registry.json`.

`main` peaked at epoch 2: val MAE 154.16 cp vs SF, Pearson 0.5537, sign accuracy 0.7084.
It overfits quickly — 768 piece-square features are too weak to generalise without
king-relative (HalfKP) features, which is the main architectural gap for Phase 13.

## Eval quality on frozen test sets (`artifacts/phase12/evals.json`)

| split | model | MAE cp | Pearson | sign acc | opening MAE | midgame MAE | endgame MAE | zero-baseline MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test_v4 (7,064) | main | 183.3 | 0.56 | 0.72 | 72.8 | 235.1 | 305.7 | 219.4 |
| test_v4 | h128 | 187.3 | 0.53 | 0.72 | 72.9 | 241.6 | 311.5 | 219.4 |
| test_v4 | wdl_game | 393.4 | 0.38 | 0.65 | 289.9 | 455.4 | 442.4 | 219.4 |
| test_b3 (7,774) | main | 134.0 | 0.47 | 0.66 | 37.5 | 127.2 | 178.1 | 130.1 |
| test_b4 (9,027) | main | 139.5 | 0.48 | 0.66 | 37.5 | 133.8 | 184.3 | 140.1 |

Game-WDL target (`wdl_game`) is far worse than SF distillation, confirming root cause 1.
Endgame calibration is the weakest slice (178-306 cp) — consistent with endgame scarcity
(~9.06% of `union_v3`).
