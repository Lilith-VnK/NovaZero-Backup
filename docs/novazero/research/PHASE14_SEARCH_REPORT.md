# Phase 14 Search Report

Runner fixes are described in `PHASE14_ARCHITECTURE.md` (`go ` prefix in
`UciCand.analyse`, `_W_CHILD_DEPTH` global in `benchmarks14.py`).

## Frozen-benchmark search ablation

Config: `configs/phase14_search_ablation.yaml` (nz14, 6,000 nodes, child depth 12,
12 workers, frozen `tactical_endgame_v1.json`, model clean E1
`artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14`).
Results: `artifacts/phase14/search_ablation/*.json` and `summary.json`.

| Variant | Options | Tactical exact % | Tactical cp loss | Endgame exact % | Endgame cp loss |
|---|---|---|---|---|---|
| legacy_search | HistMalus=0 | 60.18 | 138.01 | 33.71 | 66.73 |
| hist_malus (default) | HistMalus=1 | 62.52 | 122.43 | 33.71 | 61.98 |
| lmp_off | LMPQuad=0 | 60.91 | 127.57 | 35.27 | 68.97 |
| lmr_stronger | LMRBaseM=650, LMRDivM=2000 | 61.35 | 118.40 | 34.38 | 68.38 |
| lmr_milder | LMRBaseM=850, LMRDivM=2600 | 60.03 | 131.30 | 33.04 | 67.25 |
| see_prune2 | SeePruneDepth=2, SeePruneMargin=80 | 60.91 | 121.54 | 33.48 | 69.98 |
| rfp_margin110 | RFPMargin=110 | 63.98 | 115.69 | 33.26 | 65.75 |
| nmp_r3 | NMPRBase=3 | 59.00 | 124.18 | 33.71 | 65.06 |

HistMalus=1 (default) beats legacy on tactical exact/loss and endgame loss. RFPMargin=110
was best on tactical exact/loss but slightly worse than default on endgame exact/loss.
No variant dominates across both suites; child depth 12 differs from the main benchmark's
child depth 14, so only relative comparisons across variants are used.

## RFPMargin=110 match check

To test the RFPMargin=110 ablation under real play, 400 paired games at 6,000 nodes
(`openings_500`, seed 14, max 200 plies) were played with identical clean E1 weights:
RFPMargin=110 vs default. Transcripts confirm `setoption name RFPMargin value 110` was
applied and accepted. Result: 167 W / 94 D / 139 L, score 0.535, +19.7 Elo, 95% CI
[-10.9, +50.5], 0 forfeits/illegal/overruns
(`artifacts/phase14/search_ablation/match_rfp_margin110_vs_default_400_nodes6000.json`).

The improvement is positive but not statistically significant, so no search default was
changed and RFPMargin=110 is not promoted.
