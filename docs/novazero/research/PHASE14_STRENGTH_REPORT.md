# Phase 14 Strength Report

## Frozen tactical + endgame benchmark

1,131 rows (683 tactical, 448 endgame), 6,000 nodes, child depth 14
(`artifacts/phase14/benchmarks/*_nodes6000.json`, all n=1131, illegal=0):

| Model | Exact % | Top-3 % | Mean cp loss |
|---|---|---|---|
| H128 baseline (Phase 13 `exp_hyb_h128`) | 50.04 | 73.83 | 176.84 |
| clean E1 `exp_hyb_h128_sf12` | 49.34 | 71.97 | 206.50 |
| clean E2 `exp_hyb_h128_sf12_wdl` | 49.16 | 72.77 | 191.84 |
| clean E3 `exp_hyb2_h128_sf12` | 48.10 | 71.35 | 154.05 |

None of the clean retrains beat H128 on exact or top-3; E3 has the lowest mean cp loss.

## Head-to-head vs H128

Protocol: Phase 13 corrected UCI match runner (`experimental/phase13/tools/match_v2.py`),
identical nz14 binary sha256 `469a917b...` for both sides, balanced colors, 2 games per
opening, max 200 plies, seed 14. Candidate weights `models_clean/exp_hyb_*/nnue.nz14`;
opponent `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13`. PGNs replay legally;
0 forfeits, illegal moves, or overruns in all matches.

200-game screens (`phase13_100` openings, 6,000 nodes):

| Candidate | W-D-L | Score | Elo | 95% CI |
|---|---|---|---|---|
| clean E1 | 95-30-75 | 0.550 | +30.3 | [-14.7, +75.6] |
| clean E2 | 84-42-74 | 0.525 | +14.4 | [-29.4, +58.3] |
| clean E3 (hyb2) | 53-27-120 | 0.3325 | -105.7 | [-153.7, -58.9] |

1000-game confirmation, clean E1 vs H128 (`openings_500`, 500 opening pairs):

| Nodes | W-D-L | Score | Elo | 95% CI | Anomalies |
|---|---|---|---|---|---|
| 6,000 | 419-188-393 | 0.513 | +7.6 | [-12.2, +27.4] | 0 |
| 12,000 | 422-200-378 | 0.522 | +12.7 | [-6.9, +32.4] | 0 |

(`artifacts/phase14/matches/confirm_clean_e1_vs_h128_1000_nodes{6000,12000}.json`,
PGNs and UCI transcripts under `artifacts/phase14/matches/`.)

## Conclusion

Clean E1 is the leading clean candidate, but its score against H128 is statistically
indistinguishable from equal (both 95% CIs include 0) at 6,000 and 12,000 nodes. E2's WDL
objective did not help; E3 (hyb2) is significantly weaker in play despite the lowest
benchmark cp loss. No promotion is recommended; `release/NovaZero2_GMStyle/` remains the
official release and H128 remains the best experimentally validated candidate.

Not run in this phase: external Stockfish/Maia calibration of the clean retrains (H128's
external anchors remain from Phase 13).
