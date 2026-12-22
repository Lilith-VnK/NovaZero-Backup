# NovaZero Benchmarks and Match Protocol

This document records the evaluation methodology and the verified Phase 15 results
that led to the stable release of `phase15_e3` as `NovaZero4_GMStyle`. All numbers are
copied from `artifacts/phase15/eval/summary.json`,
`artifacts/phase15/matches/*/summary.json`, `reports/phase15_stable_promotion/`, and
`docs/novazero/phase15/PHASE15_RESULTS.md`.

**Elo values in this project are internal engine-to-engine estimates at fixed node
budgets or short time controls.** They are not human-calibrated Elo ratings and must
not be converted into claims of human playing strength.

## Offline metrics

Models are evaluated on frozen datasets with centipawn targets:

- `test_v4` (7,064 rows), `test_b3` (7,774 rows), `test_b4_clean` (8,510 rows)
- Validation set `frozen_deep/val.npz` (18,871 rows)

Metrics are MAE (cp), RMSE, bias, Pearson correlation, and sign accuracy. Lower MAE is
better.

### Frozen benchmark

`artifacts/phase14/benchmarks/tactical_endgame_v1.json` is the reference benchmark:

- 1,131 rows: 683 tactical + 448 endgame positions, built only from frozen test splits
  (stage-1 Stockfish 19 labels at depth multithreaded 12, oracle at depth 16, top-3
  multipv).
- SHA-256: `1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c`.
- Evaluation runs the engine at 6,000 nodes per position and compares the top move
  against the oracle move (child depth 14).

## Performance budget

The engine is also measured on 30 frozen positions at 6,000 nodes and on 10 positions
at a 100 ms movetime budget:

| Metric | Requirement | E3 production result |
|---|---|---:|
| Nodes per second at 6,000 nodes | ≥ 866,309 (90% of nz14 baseline) | 1,200,000 (production binary, `reports/phase15_stable_promotion/production_perf_v3.json`) |
| Mean depth at 6,000 nodes | ≥ 5.6 | 5.83 |
| Mean wall time at 100 ms movetime | ≤ 110 ms | 94.9 ms (production binary) |

The production nz15 binary was rebuilt with `-march=x86-64-v3` for the release; the
experimental build and the production build are recorded separately in
`reports/phase15_stable_promotion/` and `EXPECTED` metadata of the release. The
experimental benchmark table in `docs/novazero/phase15/PHASE15_RESULTS.md` reports
1,153,846 NPS for E3 on the experimental binary.

## Phase 15 candidate evaluation

Stage 1–3 evaluated nine entries: Phase 13 stable, clean Phase 14 E1, and Phase 15
E1–E7. Test MAE is in centipawns; the frozen benchmark is at 6,000 nodes.

| Candidate | Layout / activation | test_v4 | test_b3 | test_b4_clean | val | Exact % | Top-3 % | Mean cp loss | Blunder >300 % | NPS | Depth | Budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 13 stable | legacy (NZ13) | 170.18 | 135.49 | 143.77 | 153.13 | 48.72 | 70.82 | 188.55 | 11.14 | 833,333 | 5.63 | fail (NPS) |
| Clean E1 (Phase 14) | legacy (NZ14) | 170.93 | 136.70 | 145.89 | 153.21 | 51.90 | 72.50 | 163.48 | 8.49 | 1,016,949 | 5.73 | pass |
| E1 | legacy / ReLU | 173.12 | 135.59 | 144.23 | 154.48 | 49.34 | 72.33 | 180.71 | 9.73 | 1,855,670 | 5.70 | pass |
| E2 | shared / ReLU | 162.16 | 134.06 | 137.84 | 144.08 | 49.96 | 73.83 | 147.78 | 7.43 | 1,512,605 | 5.80 | pass |
| E3 | shared_mirror / ReLU | 164.42 | 130.42 | 135.38 | 142.47 | 49.43 | 76.48 | 161.60 | 8.31 | 1,153,846 | 5.83 | pass |
| E4 | shared_mirror / SCReLU | 166.36 | 128.75 | 135.09 | 142.91 | 50.66 | 74.80 | 185.63 | 8.05 | 972,972 | 5.53 | fail (depth) |
| E5 | shared_mirror / SCReLU H256 | 165.24 | 125.82 | 133.61 | 141.70 | 51.37 | 74.98 | 174.79 | 7.60 | 491,803 | 5.83 | fail (NPS) |
| E6 | shared_mirror / SCReLU endgame2 | 165.68 | 128.00 | 134.44 | 142.27 | 51.81 | 74.01 | 194.56 | 7.60 | 708,661 | 5.67 | fail (NPS) |
| E7 | shared_mirror / CReLU | 163.84 | 128.06 | 135.05 | 141.36 | 50.84 | 73.92 | 195.54 | 8.84 | 769,230 | 5.63 | fail (NPS) |

E3 is the only candidate satisfying all acceptance criteria: best top-3 accuracy on
the frozen benchmark among budget-passing models, the strongest fixed-node match score
against the Phase 13 stable baseline, and a passing performance budget. E5 has better
offline MAE and frozen-benchmark cp loss but fails the NPS budget and scored lower in
head-to-head play.

## Match methodology

All fixed-node matches were driven by `experimental/phase15/tools/run_matches15.py`
on the `match_v2` protocol:

- 6,000 nodes per move (fixed node budget, both sides).
- 200 colour-reversed paired-opening rounds = 400 games per match from the Phase 13
  opening bank; seed fixed.
- Both sides use the same `nz15` binary unless a binary-level comparison is named.
- Results are reported as W-D-L from the candidate's point of view, score percentage,
  and Elo with a 95% confidence interval computed from the game results.
- All matches recorded 0 forfeits, 0 illegal moves, and 0 overruns.

The two clock matches (`tc_1_0` and `tc_3_0`) are 40-game sanity checks at 60+0 and
180+0 seconds; they are not the primary promotion criterion.

## Phase 15 match results

| Match | Games | W-D-L (candidate) | Score % | Elo (95% CI) | Notes |
|---|---:|---|---:|---|---|
| E3 vs Phase 13 stable | 400 | 230-64-106 | 65.50 | +95.2 [62.6, 128.3] | same nz15 binary; primary promotion result |
| E3 (nz15) vs Phase 13 release (nz13 binary) | 400 | 266-34-100 | 70.75 | +140.0 [105.1, 175.9] | binary-level external validity |
| E3 vs clean E1 (same nz15 binary) | 400 | 210-60-130 | 60.00 | +61.0 [29.0, 93.5] | direct comparison with Phase 14 clean baseline |
| E3 (nz15) vs clean E1 (nz14 binary) | 400 | 214-64-122 | 61.50 | +69.8 [37.7, 102.3] | external validity |
| E3 vs E2 | 400 | 210-58-132 | 65.75 | +59.8 [27.6, 92.2] | mirroring effect; recorded as `e2_vs_e3` (E2 perspective: 132-58-210, −59.8 [−92.2, −27.6]) |
| E2 vs Phase 13 stable | 400 | 202-62-136 | 58.25 | +50.0 [18.1, 82.1] | same nz15 binary |
| E5 vs Phase 13 stable | 400 | 200-62-138 | 57.75 | +46.9 [15.0, 79.0] | H256 slower per move |
| E2 vs clean E1 | 400 | 176-44-180 | 49.50 | −3.1 [−35.5, +29.2] | statistical tie |
| CounterMove on vs off | 400 | 154-112-134 | 52.50 | +13.6 [−16.5, +43.7] | not statistically significant |
| E3 vs Phase 13 stable, 1+0 (60+0) | 40 | 21-9-10 | 63.75 | +79.3 [−19.0, +182.0] | time-control sanity |
| E3 vs Phase 13 stable, 3+0 (180+0) | 40 | 30-4-6 | 80.00 | +212.6 [96.7, 344.4] | time-control sanity |

### Statistical interpretation

- **Significant:** E3 vs Phase 13 stable (+95.2), E3 vs clean E1 on both binaries
  (+61.0 / +69.8), E3 vs E2 (+59.8), E3 vs Phase 13 release binary (+140.0). All CIs
  exclude zero at 400 games.
- **Not significant / inconclusive:** E2 vs clean E1 (−3.1), CounterMove on/off
  (+13.6), and the 1+0 clock match (+79.3 at 40 games, CI includes 0). These must not
  be cited as proven improvements.
- **Clock sanity:** the 3+0 result CI excludes zero but covers only 40 games; it is
  consistent in direction with the fixed-node result, not a replacement for it.

### Historical context (Phase 13/14)

- Phase 13 promoted `exp_hyb_h128` (legacy 1,728-input hybrid, 225,601 params,
  12 epochs) to `release/NovaZero3_GMStyle/` (v3.0.0).
- Phase 14 clean `exp_hyb_h128_sf12` was statistically level with Phase 13 H128 over
  1,000 games at 6,000 nodes (+7.6 Elo, CI [−12.2, +27.4]) and at 12,000 nodes (+12.7
  Elo, CI [−6.9, +32.4]); `hyb2` was −105.7 Elo over 200 games. Phase 14 made no
  promotion.

## Reproducing evaluations and matches

```bash
python3 -m experimental.phase15.tools.evaluate_candidates15 \
  --candidate phase13_stable=release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13 \
  --candidate phase14_clean_e1=artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14 \
  --candidate phase15_e3=artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15 \
  --offline --benchmark --perf

python3 -m experimental.phase15.tools.run_matches15 \
  --name e3_vs_p13 \
  --out artifacts/phase15/matches/e3_vs_p13 \
  --cand-eval release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15 \
  --opp-eval release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13
```

The production release verification additionally runs the frozen benchmark protocol
through `release/NovaZero4_GMStyle/tools/verify_release.py`; see
[`docs/novazero/RELEASES.md`](RELEASES.md).
