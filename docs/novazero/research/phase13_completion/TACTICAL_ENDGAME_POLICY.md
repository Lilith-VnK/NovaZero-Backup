# Phase 13 Completion: Weakness Analysis and Targeted Experiments

All numbers below come from files under `artifacts/phase13/completion/analysis/` and
`artifacts/phase13/completion/policy/` and were re-checked by `verify_completion.py`.

## Evaluation subsets (exp_hyb_h128 vs matched dense exp_kb1_h256_e12)

| Subset | exp_hyb_h128 MAE cp | exp_kb1_h256_e12 MAE cp | Constant baseline |
|---|---:|---:|---:|
| test_v4 (n=7064) | 154.51 | 167.76 | 219.44 |
| test_b3 (n=15000) | 124.16 | 129.01 | 130.10 |
| test_b4 (n=1500) | 126.79 | 130.83 | 140.08 |
| test_b4_clean (n=8510) | 130.24 | 133.86 | 141.99 |

exp_hyb_h128 Pearson: 0.6867 (test_v4), 0.6246 (test_b4), 0.6156 (test_b4_clean).

## Paired per-position endgame analysis (500 FENs, 250 test_b3 + 250 test_b4_clean)

`endgame_paired.json`: SF depth-12 oracle, `go nodes 6000`, 10k bootstrap resamples
(seed 1313). Mean cp loss (lower is better), hit rate (loss <= 50 cp), blunder rate
(loss > 200 cp).

| Model | Mean cp loss | Median | Hit <=50 | Blunder >200 |
|---|---:|---:|---:|---:|
| exp_hyb_h128 | 48.51 | 8.0 | 75% (375/500) | 6.6% (33/500) |
| exp_kb1_h256_e12 | 72.70 | 7.5 | 76.6% (383/500) | 8.0% (40/500) |
| hyb_h128 (pre-completion data) | 51.86 | 9.0 | 73.8% (369/500) | 7.4% (37/500) |
| exp_hyb_h128_ew3 | 45.43 | 8.0 | 77.4% (387/500) | 6.0% (30/500) |

Paired bootstrap mean differences (a - b):
- exp_hyb_h128 vs exp_kb1_h256_e12: -24.19 cp, CI95 [-65.79, +0.43], ties 267/500.
- exp_hyb_h128 vs hyb_h128: -3.35 cp, CI95 [-11.42, +4.92], ties 230/500.
- exp_hyb_h128 vs exp_hyb_h128_ew3: +3.07 cp, CI95 [-5.00, +11.41], ties 264/500.

Split summary for exp_hyb_h128: test_b3 mean 52.34 cp (median 9.0, hit 74%),
test_b4_clean mean 44.67 cp (median 7.0, hit 76%); exp_kb1_h256_e12 test_b3
51.67 cp (median 6.0, hit 76.8%) and test_b4_clean 93.72 cp (median 8.0,
hit 76.4%). Heavy right tails (max loss up to 9793 cp for
the dense model) dominate mean differences; medians and hit rates are close.

## Expanded tactical set (500 frozen positions, SF depth-12 oracle, 6000 nodes)

`tactical_frozen_set.json` + `tactical_results.json`, category breakdown by tactical
motif (quiet, intermediate, defense, king_attack, tactical_endgame, tactical).

| Model | Mean cp loss | p90 | Hit <=50 | Blunder >200 |
|---|---:|---:|---:|---:|
| exp_hyb_h128 | 168.15 | 274.4 | 57.2% (286/500) | 15.2% (76/500) |
| exp_kb1_h256_e12 | 139.75 | 285.9 | 55.4% (277/500) | 16.8% (84/500) |
| hyb_h128 | 197.96 | 239.4 | 54.8% (274/500) | 13.8% (69/500) |
| exp_hyb_h128_ew3 | 142.94 | 239.1 | 56.2% (281/500) | 14.2% (71/500) |

exp_hyb_h128 has the best hit rate and fewer blunders than the dense model but a
higher mean loss driven by rare catastrophic lines (max 10342 cp). Weakest
categories for exp_hyb_h128: defense (mean 299.6 cp), tactical_endgame (237.5 cp)
and tactical (109.1 cp, hit 51%).

## Targeted endgame training

`exp_hyb_h128_ew3` (expanded 734,709-row dataset, 12 epochs, 3x endgame sample weight):
best epoch 8, val MAE 139.48 cp, test_v4 158.01, test_b4_clean 133.66 vs
exp_hyb_h128 139.94 / 154.51 / 130.24.
Game match at 6000 nodes (96 games = 48 openings x2 colors, candidate = ew3):

- exp_hyb_h128_ew3 vs exp_hyb_h128: 31-19-46, score 0.4219, -45.6 Elo,
  CI95 [-110.3, +18.1].

The small validation gain did not translate into game strength; the match CI
includes zero and the point estimate is negative. Endgame weighting is rejected.

## Policy head

`policy_results.json` (human dataset split by game, 18,917 val / 18,821 test rows):
val top-1 0.2036, top-3 0.4056, top-5 0.5173; CE 2.8228 vs uniform 3.2380.
Unseen-expanded-train test (n=755): top-1 0.2821, top-5 0.6199.

Objective move quality vs SF depth-12 oracle on 200 positions:
- policy top-1: mean cp loss 230.1, 50/200 blunders (>200 cp), hit <=50 cp 115/200
- eval-only searched move (6000 nodes): mean cp loss 50.6, 11/200 blunders, hit 147/200
- human move: mean cp loss 37.0, 6/200 blunders, hit 164/200
- policy top-1 agrees with human top move 27.0%.

Engine matches (6000 nodes, 96 games each, vs eval-only baseline):
- policy order only (all legal moves kept): 42-19-35, +21.2 Elo, CI [-42.4, +85.2]
- policy search restricted to top-k:
  - k=4: 0-0-96, unbounded below, CI upper -677.8 Elo
  - k=8: 1-8-87, -409.4 Elo, CI [-540.9, -300.5]
  - k=16: 12-24-60, -147.2 Elo, CI [-217.0, -80.9]
  - k=32: 33-27-36, -8.5 Elo, CI [-70.1, +53.0]

The monotonic k-scaling shows the 0-0-96 result is caused by the top-4 policy
restriction removing tactical defences, not by a wrapper failure: the wrapper
correctly emits legal `searchmoves`, the engine honours them, and the same wrapper
with k=32 is statistically equal to eval-only. Policy search restriction is
rejected.
