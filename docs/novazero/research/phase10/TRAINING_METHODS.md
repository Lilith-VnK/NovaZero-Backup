# Phase 10 — Training methods research

Date: 2026-12-19. Scope: NovaZero's config-driven trainer (`novazero/train.py`), external
training literature reviewed, and Phase 10 controlled calibration/training experiments.

## NovaZero pipeline as implemented

- Config-driven YAML (`configs/*.yaml`) -> `python3 -m novazero.train --config <yaml>`.
- Data: `union_v3` (407,451 train / 18,871 val rows; 7,372 / 328 games; game-disjoint
  split, verified in `artifacts/phase10/audit.json`).
- Features: 41,600-dim binary piece/attack features (`feature_version: 2`), fixed seed
  (202606), best-validation checkpoint selection (`select_metric: wdl`), exports to
  `model_export.npz` with a model card (weights SHA-256, training history).
- Model: H=64, H2=64 MLP with optional policy head and optional WDL expert heads
  (shared, phase2, piece4, gate); 2.79M parameters; CPU-viable.
- Measured cost (16-core CPU, no GPU): 600 steps, batch 4096, 407k rows =
  42.45 s (gate_draw05, 16 threads) and 68.5 s (shared_draw05, 4 threads).

## External references consulted

- Stockfish NNUE trainer (`official-stockfish/nnue-pytorch`, GPL-3.0): supervised
  training on Stockfish self-play positions (with optional Leela data), feature
  transformer + MLP, quantization-aware export; GPU-oriented (Docker + CUDA/ROCm).
  https://github.com/official-stockfish/nnue-pytorch
- Stockfish engine source (`official-stockfish/Stockfish`, GPL-3.0): NNUE evaluation,
  alpha-beta/PVS, transposition table, LMR, syzygy.
  https://github.com/official-stockfish/Stockfish
- Leela Chess Zero transformer progress (2024-02-28): wide attention/transformer
  policy-value net (`BT4`), trained at large GPU scale; accepted at ICLR 2026 as
  "Chessformer". https://lczero.org/blog/2024/02/transformer-progress/
- Maia-2 (Tang et al., arXiv:2409.20553): skill-aware attention for human move
  prediction across rating levels. Useful for human-style *conditioning*, not as a
  trainer for engine strength (Maia remains opponent-only in NovaZero).
- Gumbel AlphaZero planning (Danihelka et al., arXiv:2107.00848) and KataGo
  auxiliary-target/self-play efficiency (Wu, arXiv:1902.10565): the standard
  sample-efficiency fixes for AlphaZero-style pipelines if self-play is attempted.

## Findings from Phase 9 models (measured)

- Training history shows validation loss bottoming early: shared best step 100, gate
  200, gate_draw05 200, phase2 100, piece4 200 (out of 600). Exports use the best
  validation checkpoint, so longer schedules did not help at the current LR/weight
  decay.
- Draw-class weighting `[1.0, 0.5, 1.0]` trades calibration across domains:
  p9_gate_draw05 v4_test CE 0.9163 / ECE 0.0481 vs p9_gate 0.9573 / 0.0319, but
  gm_v3_test CE 1.2769 / ECE 0.2156 vs p9_gate 1.1209 / 0.0845. The v4 split is
  decisive-heavy (5.6% draws) and gm_v3 is draw-rich (43.8% draws); the loss
  weighting changes the predicted draw rate without fixing the distribution shift.
- Consecutive-ply rows dominate: 97.5% of `union_v3` train rows have a row from the
  same game at ply-1 (mean 55.3 rows/game), so minibatch steps see strongly
  correlated samples; the effective sample size is closer to the number of games
  (7,372) than to row count (407,451).

## Phase 10 experiments

### E10-1 — union-val temperature refit as an evaluation-scale control

Fit T on `union_v3/val` for every Phase 5-9 export (`novazero/phase10_calibration.py`,
`configs/phase10_calibrate.yaml`), then measure frozen v4_test and gm_v3_test:

| Model | T | v4 CE before -> after | gm CE before -> after | gm ECE before -> after |
|---|---:|---|---|---|
| phase5_official | 4.7731 | 0.9116 -> 1.0314 | 1.3445 -> 1.1229 | 0.2327 -> 0.0826 |
| phase7_candidate | 2.4993 | 0.9096 -> 0.9637 | 1.2840 -> 1.1221 | 0.2239 -> 0.0937 |
| p9_shared | 1.2719 | 0.9608 -> 0.9717 | 1.1299 -> 1.1084 | 0.1040 -> 0.0727 |
| p9_phase2 | 1.1706 | 0.9620 -> 0.9701 | 1.1156 -> 1.1047 | 0.0613 -> 0.0429 |
| p9_piece4 | 1.0156 | 0.9657 -> 0.9667 | 1.1151 -> 1.1141 | 0.0516 -> 0.0496 |
| p9_gate | 1.1895 | 0.9573 -> 0.9663 | 1.1209 -> 1.1077 | 0.0845 -> 0.0635 |
| p9_gate_draw05 | 2.5093 | 0.9163 -> 0.9691 | 1.2769 -> 1.1222 | 0.2156 -> 0.0869 |

No single T improves both frozen sets. The Phase 5 export is already calibrated on its
own split (h64 T=2.0616 baked in), so refitting on union_v3 double-calibrates it and
hurts v4 (CE 0.9116 -> 1.0314). Temperature fixes the draw-rate bias of draw-weighted
models on GM data but necessarily degrades the decisive-heavy v4 set.

### E10-2 — WDL-temperature dose-response in search

Pre-registered in `artifacts/phase10/preregistration.json`. Scaled exports of
p9_gate_draw05 at T=0.5, 0.75, 4.0 (`artifacts/phase10/models_scale_sweep/`) are
matched against Phase 5 at 6000 nodes (96 games). Known points: T=1 raw +58.5 +/- 33.7
(Phase 9), T=2.5093 calibrated -43.7 +/- 37.1 (E10-1). Results are written to
`artifacts/phase10/benchmarks/sweep_*_nodes6000.json` and summarized in
`artifacts/phase10/results_summary.json`. This separates "better probability
calibration" from "better search signal".

### E10-3 — draw-weight factorial control

Pre-registered in `artifacts/phase10/preregistration_e10_3.json`. Trains
`artifacts/phase10/models/shared_draw05` with `configs/phase10_shared_draw05.yaml`:
identical to `phase9_shared.yaml` except `wdl_class_weights: [1.0, 0.5, 1.0]`.
Completes the 2x2 design shared/gate x no-draw/draw using the existing Phase 9
6000-node cells, testing whether the +58.5 Elo of p9_gate_draw05 came from draw
weighting or from the gated architecture. Export SHA-256
`c0bda7b5f90b63920b16745908070b33e654fd6794929bbeedaa83d775b51506`; best val at step
200 (logloss 1.13171).

## Full-scale GPU recipe (not run here; no GPU in this environment)

Smoke (CPU, already run): `python3 -m novazero.train --config configs/phase10_shared_draw05.yaml`
(log at `artifacts/phase10/logs/train_shared_draw05.log`, metrics in
`artifacts/phase10/models/shared_draw05/model_card.json`).

Full run on one GPU (suggested 1x A100 80GB or 1x RTX 4090 24GB for a larger model up
to ~10-20M params, bf16, batch 4096-16384): keep `novazero.train` unchanged and raise
`H`/`H2`, `epochs`, and enable `amp: true`; expected wall time on A100 is minutes per
600-step run at H=64, hours only for 100M+ param transformer-scale models. Prerequisite
work before any GPU spend: an early-stopping/LR schedule experiment and a
game-level data loader that samples positions rather than dense consecutive plies.
