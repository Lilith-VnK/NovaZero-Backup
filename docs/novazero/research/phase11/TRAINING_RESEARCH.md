# Phase 11 training research

## Objectives are separate

NovaZero trains a WDL head and a 1,858-action policy head on GM/human game
positions. Phase 10 and Phase 11 show that these objectives have different
meanings:

- WDL CE / ECE measure statistical outcome prediction.
- Policy CE and top-1/top-3 measure human decision similarity.
- Search compatibility (score scale, candidate width, stability) determines
  playing strength under a chosen search budget.
- Match Elo against a fixed opponent measures practical strength at a specified
  node/time control.

No one metric may stand in for another. Phase 10's calibrated T=4.0 achieved the
lowest validation CE (1.0657) but with the default 40 cp style margin produced a
wide candidate band (20.38 candidates) and did not translate into a robust match
improvement. T=0.5 had much worse validation CE (1.4505) and narrow candidate
width (1.62), and its objective-only 12000-node result was -73.5 ± 41.8 Elo.

## Data-density experiment (E11-2)

`novazero/phase11_data.py` creates a derived split from frozen `union_v3`:

- source train: 407,451 rows / 7,372 games, median 51 rows/game, 0 duplicate FENs;
- derived `union_v3_cap32`: 215,789 rows / 7,372 games, max 32 evenly spaced
  positions/game, median 32, 0 duplicate FENs, 0 train/val game-hash overlap;
- validation remains the exact frozen `union_v3/val.npz` (328 games, 18,871 rows).

Training `shared_draw05` architecture with identical recipe (`wdl_class_weights
[1.0, 0.5, 1.0]`, policy weight 1.0, batch 4096, lr 0.0015, 6 epochs) on the
capped split took 318 steps / 39 s CPU and reached final/best val logloss 1.1548
(policy CE 3.0446, top-1 0.1521), compared with 1.1317 for the full split's
shared_draw05 run. The capped split therefore traded 47% of rows for about 0.023
val CE. Match screens are recorded in `results_summary.json`; this is a controlled
screen, not a promotion claim.

## Draw weighting

Phase 10 E10-3 found shared architecture with draw class weight 0.5 matched the
Phase 9 gated gain at 6000 nodes (+58.5 ± 44.6), implying draw weighting rather
than gating drove the gain. Phase 11 keeps the draw-weighted recipe and measures
its interaction with scale and data density rather than retuning temperature
until a favorable result appears. The results show why: draw weighting and
temperature change WDL confidence and style-band width jointly.

## Methods considered and status

| Method | Evidence / decision |
|---|---|
| Supervised WDL + policy from GM games | Current baseline; frozen splits; keep. |
| Draw/result class weighting | Real Phase 9/10 effect at 6000 nodes; budget-dependent; continue only with two-budget confirmation. |
| Temperature/WDL calibration | Lowers CE but not strength; use only with search-compatible margin; no blind tuning. |
| Game-capped/position-balanced sampling | Implemented and audited; H64 candidate trained; screening result recorded; no promotion. |
| Self-play / RL | Earlier phases produced RL smoke artifacts; not repeated this phase on CPU without a clear compute budget. Must be labeled self-play, not human GM data. |
| Distillation / teacher labels | Feasible only as a future CPU path with declared engine-generated labels; Stockfish was used here only as an evaluation oracle, never as training data. |
| Auxiliary tactical/phase heads | Recommended future direction for GM intelligence; needs separate loss weights and frozen-test evaluation. |
| GPU-scale training | Not available on this host (`torch.cuda.is_available() == False`); prepared configs run on CPU, GPU commands are documented as unrun. |

## Reproducibility rules

Every run records config path, seed, split manifest, steps, validation metrics,
checkpoint/model export hashes, and benchmark JSON/PGN. Historical splits and
checkpoints are never overwritten: derived data lives under `artifacts/phase11/`
and all baselines remain hash-verified in `artifacts/phase11/preservation/`.
