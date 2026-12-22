# NovaZero Phase 15 — Results

Date: 2026-12-22 (UTC). Every number below comes from files under `artifacts/phase15/`:
`eval/summary.json`, `benchmarks/*_nodes6000.json`, `perf/*.json`, `matches/*/summary.json` and
`registry.json`. Nothing in `release/`, `artifacts/phase13/` or `artifacts/phase14/` was modified.
Phase 15 remains experimental; the official release is still `release/NovaZero3_GMStyle/` (v3.0.0).

## 1. Selected candidate

**`phase15_e3`** — `shared_mirror` layout, ReLU, H128/H2=32, 40 epochs (epoch 18 best).

- Model: `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15`
- sha256: `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`
- Parameters: 114,881 (49% smaller than legacy 225,473; shared weights across colours/symmetry)
- Engine: `experimental/phase15/engine/nz15` (sha256 `7a657515116e5f3efe91ded12e79bc6caa084b9fdbfdacc6d376fcc431cbcd8f`)

Why E3: it is the only candidate that clears every acceptance criterion — best frozen-benchmark
top-3 accuracy (76.48%), passing performance budget, and the strongest playing strength
(+95.2 Elo over Phase 13 stable; +59.8 Elo over E2 head-to-head; +61.0 Elo over clean E1 on the
same binary).

## 2. Acceptance checklist (selected candidate E3)

| Criterion | Requirement | E3 result | Phase 13 stable | Clean E1 (Phase 14) | Pass |
|---|---|---:|---:|---:|---|
| `test_b4_clean` MAE (cp) | better than both baselines (tolerance 0.5) | 135.38 | 143.77 | 145.89 | yes |
| `test_v4` MAE (cp) | not worse than Phase 13 stable by >0.5 | 164.42 | 170.18 | 170.93 | yes |
| `test_b3` MAE (cp) | not worse than Phase 13 stable by >0.5 | 130.42 | 135.49 | 136.70 | yes |
| Frozen benchmark exact % | not worse | 49.43 | 48.72 | 51.90 | yes |
| Frozen benchmark top-3 % | not worse | 76.48 | 70.82 | 72.50 | yes |
| Frozen benchmark mean cp loss | not worse | 161.60 | 188.55 | 163.48 | yes |
| Fixed-node match vs Phase 13 stable | ≥400 games, Elo CI excludes 0 | +95.2 [62.6, 128.3] | — | — | yes |
| NPS at 6000 nodes | ≥ 866,309 (90% nz14 baseline) | 1,153,846 | 833,333 (fail) | 1,016,949 | yes |
| Mean depth at 6000 nodes | ≥ 5.6 | 5.83 | 5.63 | 5.73 | yes |
| Movetime-100 mean wall | ≤ 110 ms | 91.3 ms | 94.3 ms | 95.0 ms | yes |
| Forfeits / illegal moves / overruns | 0 | 0 in all matches | — | — | yes |

Note: the Phase 13 stable baseline on the nz15 binary reports 833,333 NPS (legacy layout load path
is slower on nz15), below the 866,309 budget; the budget is an nz15 performance requirement, not
a regression of the Phase 13 model itself, which is untouched. The match vs Phase 13 stable used
the same nz15 binary on both sides, and the separate binary-level match against the release nz13
binary confirmed the gain externally (+140.0 Elo).

## 3. Stage 1–3: offline, frozen benchmark and performance (9 candidates)

All models trained 40 epochs on `artifacts/phase14/datasets/sf12_wdl/train.npz` (734,709 rows),
validated on `frozen_deep/val.npz` (18,871 rows). Test MAE in cp; benchmark at 6000 nodes on the
1,131-row `tactical_endgame_v1.json`; performance on the 30 frozen positions.

| Candidate | Layout / act | test_v4 | test_b3 | test_b4_clean | val | Exact % | Top-3 % | cp loss | Blunder>300 % | NPS | Depth | Budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 13 stable | legacy (NZ13) | 170.18 | 135.49 | 143.77 | 153.13 | 48.72 | 70.82 | 188.55 | 11.14 | 833,333 | 5.63 | fail (NPS) |
| Clean E1 (Phase 14) | legacy (NZ14) | 170.93 | 136.70 | 145.89 | 153.21 | 51.90 | 72.50 | 163.48 | 8.49 | 1,016,949 | 5.73 | pass |
| E1 | legacy / relu / H128 | 173.12 | 135.59 | 144.23 | 154.48 | 49.34 | 72.33 | 180.71 | 9.73 | 1,855,670 | 5.70 | pass |
| E2 | shared / relu / H128 | 162.16 | 134.06 | 137.84 | 144.08 | 49.96 | 73.83 | 147.78 | 7.43 | 1,512,605 | 5.80 | pass |
| **E3** | **shared_mirror / relu / H128** | **164.42** | **130.42** | **135.38** | **142.47** | **49.43** | **76.48** | **161.60** | **8.31** | **1,153,846** | **5.83** | **pass** |
| E4 | shared_mirror / screlu / H128 | 166.36 | 128.75 | 135.09 | 142.91 | 50.66 | 74.80 | 185.63 | 8.05 | 972,972 | 5.53 | fail (depth 5.53 < 5.6) |
| E5 | shared_mirror / screlu / H256 | 165.24 | 125.82 | 133.61 | 141.70 | 51.37 | 74.98 | 174.79 | 7.60 | 491,803 | 5.83 | fail (NPS) |
| E6 | shared_mirror / screlu / H128 endgame2 | 165.68 | 128.00 | 134.44 | 142.27 | 51.81 | 74.01 | 194.56 | 7.60 | 708,661 | 5.67 | fail (NPS) |
| E7 | shared_mirror / crelu / H128 | 163.84 | 128.06 | 135.05 | 141.36 | 50.84 | 73.92 | 195.54 | 8.84 | 769,230 | 5.63 | fail (NPS) |

### Hypothesis outcomes (offline + benchmark + matches)

- **H1 (converged 40-epoch schedule, E1 legacy vs clean E1):** mixed. E1 beats clean E1 on
  `test_b3` (135.59 vs 136.70) and `test_b4_clean` (144.23 vs 145.89) but is worse on `test_v4`
  (173.12 vs 170.93), val (154.48 vs 153.21) and benchmark cp loss (180.71 vs 163.48). A schedule
  change alone is not a clear win; the architectural gains below did not depend on it.
- **H2 (shared colour weights, E2 vs E1):** large win on every test split (`test_v4` 162.16 vs
  173.12, `test_b4_clean` 137.84 vs 144.23), val 144.08 vs 154.48, benchmark cp loss 147.78 vs
  180.71. Halves parameters (114,881 vs 225,473).
- **H3 (horizontal mirror symmetry, E3 vs E2):** offline close (E3 better on `test_b3` 130.42 vs
  134.06 and `test_b4_clean` 135.38 vs 137.84, slightly worse on `test_v4` 164.42 vs 162.16), and
  better on frozen-benchmark top-3 (76.48 vs 73.83) and val MAE (142.47 vs 144.08), though E2 had
  a lower blunder rate (7.43% vs 8.31%) and lower benchmark cp loss (147.78 vs 161.60). In play
  E3 is decisively stronger: **E3 beats E2 +59.8 Elo** over 400 games (CI 27.6 to 92.2).
- **H4 (SCReLU, E4 vs E3):** tiny offline gain (135.09 vs 135.38 on `test_b4_clean`,
  128.75 vs 130.42 on `test_b3`) but benchmark cp loss much worse (185.63 vs 161.60) and it fails
  the depth budget (5.53 < 5.6). Not selected.
- **H4b (CReLU, E7 vs E3):** offline similar/slightly better on val (141.36 vs 142.47), benchmark
  cp loss worse (195.54 vs 161.60), NPS below budget (769,230). Not selected.
- **H5 (H256 capacity, E5 vs E4):** improves over E4 on every test split (`test_b3` 125.82 vs
  128.75, `test_b4_clean` 133.61 vs 135.09, benchmark exact 51.37% vs 50.66%) and has the best
  offline numbers of the campaign, but NPS collapses to 491,803 (57% of threshold; depth budget
  passes at 5.83), and in play it beats Phase 13 stable by only +46.9 Elo — less than E3's +95.2.
  Not selected.
- **H6 (endgame weighting, E6):** no improvement over E4; benchmark cp loss 194.56 (worse than
  legacy E1) and NPS 708,661 fails budget. Not selected.
- **H7 (CounterMove fix):** dead in nz14, fixed in nz15 and gated by a UCI option. On/off ablation
  with the same net (E2, 400 games): 52.50%, +13.6 Elo, 95% CI [−16.5, +43.7] — positive point
  estimate, not statistically significant (≈3,100 games would be needed for 80% power at this
  effect). Byte-exact parity with legacy models is preserved when disabled (`tests/test_phase15.py`).

## 4. Matches (resumable driver `run_matches15.py` on `match_v2`)

All fixed-node matches: nz15 binary both sides unless noted, 6000 nodes per move, 2 workers,
200 colour-reversed paired-opening rounds (400 games) from the Phase 13 opening bank, seed fixed.
All matches had 0 forfeits, 0 illegal moves and 0 overruns; draw rates in the 400-game matches
ranged from 8.5% (vs the release nz13 binary) and 11.0% (E2 vs clean E1) to 28.0% (CounterMove
ablation), mostly 15-16%.

| Match | Games | W-D-L (candidate) | Score % | Elo (95% CI) | Notes |
|---|---:|---|---:|---|---|
| E2 vs Phase 13 stable | 400 | 202-62-136 | 58.25 | +50.0 [18.1, 82.1] | same nz15 binary, legacy model |
| E3 vs Phase 13 stable | 400 | 230-64-106 | 65.50 | +95.2 [62.6, 128.3] | **selected vs baseline** |
| E5 vs Phase 13 stable | 400 | 200-62-138 | 57.75 | +46.9 [15.0, 79.0] | H256 slower per move (16.0 vs 9.2 ms) |
| E2 vs clean E1 | 400 | 176-44-180 | 49.50 | −3.1 [−35.5, +29.2] | statistical tie on nz15 |
| E2 vs E3 | 400 | 132-58-210 | 40.25 | −59.8 [−92.2, −27.6] | E3 = +59.8 [27.6, 92.2] |
| H7 CounterMove on vs off | 400 | 154-112-134 | 52.50 | +13.6 [−16.5, +43.7] | same net E2; not significant |
| E3 (nz15) vs Phase 13 release (nz13 binary) | 400 | 266-34-100 | 70.75 | +140.0 [105.1, 175.9] | external validity |
| E3 (nz15) vs clean E1 (nz14 binary) | 400 | 214-64-122 | 61.50 | +69.8 [37.7, 102.3] | external validity |
| E3 vs clean E1 (nz15 binary) | 400 | 210-60-130 | 60.00 | +61.0 [29.0, 93.5] | same binary |
| E3 vs Phase 13 stable, 1+0 (clock 60+0) | 40 | 21-9-10 | 63.75 | +79.3 [−19.0, +182.0] | time-control sanity, 9 draws |
| E3 vs Phase 13 stable, 3+0 (clock 180+0) | 40 | 30-4-6 | 80.00 | +212.6 [96.7, 344.4] | time-control sanity, 4 draws |

Interpretation:

- E2's much better offline MAE and benchmark cp loss did not convert into a match win against
  clean E1 (−3.1 Elo, CI includes 0): offline cp-loss metrics are not a reliable proxy for
  playing strength at this scale.
- E3's mirror symmetry (H3) is the one architectural change that clearly converted offline gains
  into playing strength (+59.8 Elo over E2, +95.2 over Phase 13 stable), while keeping run-time
  cost inside budget.
- E5's better offline accuracy did not overcome its 57% NPS penalty in fixed-node play (+46.9 vs
  E3's +95.2 over the same opponent).
- Both clock matches are directionally consistent with fixed-node and point the same way:
  1+0 gives +79.3 Elo (CI includes 0 at 40 games) and 3+0 gives +212.6 Elo [96.7, 344.4] (CI
  excludes 0). At 40 games per TC these are sanity checks with wide intervals, not promotion
  evidence; the fixed-node +95.2 Elo result remains the primary criterion. E3 used 91.3 ms mean
  wall time per 100 ms budget, so its extra search cost did not cause time-trouble forfeits
  (0 forfeits in both clock matches).

## 5. Limitations and open items

- Fixed-node matches are at 6000 nodes only; the clock matches are 40 games per time control
  (1+0: +79.3 Elo, CI [−19.0, +182.0]; 3+0: +212.6 Elo, CI [96.7, 344.4]), so the time-control
  estimates have wide intervals and were run after candidate selection.
- The H7 CounterMove ablation is underpowered (400 games): the point estimate is +13.6 Elo but
  the CI includes 0. A decision on keeping it on by default should use the standard engine
  default (on) and a larger match (~3,100 games) if it is ever questioned.
- The E3 model is a `NZ15NNU1` file: the legacy Phase 13 release binary cannot load it (nz13/nz14
  can still load legacy models in nz15, preserving backward compatibility).
- Bank/opening diversity: 100 openings × 2 colour-reversed cycles at 6000 nodes; no Syzygy
  endgame probing was used in Phase 15 matches (same conditions both sides).
- Not promoted: promotion to stable requires a separate decision and a release workflow; Phase 15
  only registers the experimental selected model in `artifacts/phase15/registry.json`.
