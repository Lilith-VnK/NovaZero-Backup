# Phase 7 — Neural recovery, search interaction and Grandmaster data development

Date: 2026-12-18 (UTC). Phase 5 release `release/NovaZero2_GMStyle/` remains the official release; Phase 6 candidates (`union_h64`, GM-v3 style) and all Phase 7 models remain experimental. No release promotion.

## 1. Phase 5/6 preservation

- `artifacts/phase7/registry.json` (created 2026-12-18T09:43:34Z) records the official release and experimental candidates.
- Tree hashes re-computed at the end of Phase 7 match the registry exactly: `release/NovaZero2_GMStyle` (`e9410e35831c1fd2cebac43b466b422db6832de689ec9a588d1687be57c123fb`), `release/NovaZero1_GMStyle` (`1aaf58ea62cff86c42ab8593be4e2bcc80e8d44056de6cbd703e25a2e37f5f6b`), `artifacts/phase6/union_v3` (`60b987367a74c0ee5fe8b8681aa047ce110e5c31b42e0fa2b6f9c06e8443a9cd`), `artifacts/phase6/gm_broadcast_v3` (`855e9663c9eab5ddc3a91e9d5890fcb4ff86630984ff4c5c16ba63780b30eb46`).
- Phase 6 datasets stay untouched: the new GM-v4 build is written to `artifacts/phase7/gm_broadcast_v4/`; v3 audit is preserved at `artifacts/phase7/gm_dataset_audit_v3.json`.
- The Phase 4 sealed test was not used for tuning; temperatures are fitted on v4 val only. Frozen evaluation sets: `evals/phase5_engine_eval.jsonl` (60 positions), v4 test (7,064), gm_v3 test.

## 2. Code audit and fixes

- `novazero/phase7_gm_data.py`: split-overlap counting no longer special-cases three splits. `multi_split_overlap()` counts items present in more than one split for any number of splits, and is used for players, FIDE IDs, game hashes and FENs in both `audit_v3()` and `build_v4()`. The audit now keys players by the v4 canonical `identity_key` when present and computes game-hash overlap instead of hardcoding 0; split names are read from the manifest.
- `novazero/train.py`: `wdl_class_weights` length is validated against the WDL target dimension (`train_data["wdl"].shape[-1]`) instead of a literal 3.
- Regression tests added in `tests/test_phase7.py` (`test_multi_split_overlap_generalises_to_any_split_count`, `test_train_class_weight_length_derived_from_wdl_targets`).

## 3. WDL regression root causes

Diagnosis: `novazero/phase7_diagnose.py` with `configs/phase7_diagnose.yaml` -> `artifacts/phase7/wdl_diagnosis.json`, `artifacts/phase7/paired_eval.json`, `artifacts/phase7/experiment_eval.json`.

Labels and splits are clean: zero FEN/game/player overlap across train/val/test in v4, gm_v2, gm_v3 and union_v3 (val/test); v4, gm_v2 and gm_v3 have zero duplicate or conflicting FENs; union_v3 val has 9 duplicate / 4 conflicting FENs out of 6,064 (0.1%, minor).

The dominant cause is a **label-prior distribution shift**:

| dataset | train W/D/L | val W/D/L | test W/D/L |
|---|---|---|---|
| v4 (Phase 5) | 0.465 / 0.075 / 0.461 | 0.457 / 0.090 / 0.453 | 0.473 / 0.055 / 0.471 |
| gm_v2 | 0.321 / 0.360 / 0.319 | 0.293 / 0.415 / 0.292 | 0.281 / 0.441 / 0.278 |
| gm_v3 | 0.317 / 0.369 / 0.314 | 0.280 / 0.443 / 0.277 | 0.283 / 0.438 / 0.280 |
| union_v3 | 0.378 / 0.247 / 0.375 | 0.347 / 0.310 / 0.343 | — |

GM broadcast games contain ~3-5x more draws than v4. `eval60` is 29 win / 3 draw / 28 loss; v4 test target counts are 0.473 / 0.055 / 0.471. A model trained with plain cross-entropy on broadcast-heavy union data shifts its predictions toward draws; top-1 accuracy and log-loss on the win/loss-heavy frozen sets drop. This is consistent with the Phase 6 regression (eval60 top-1 0.567 -> 0.433).

Frozen evaluation results (eval60 top-1; gate 0.45; paired exact test is vs Phase 5 on the same 60 positions):

| model | data / change | eval60 top-1 | v4 test top-1 / CE | gm_v3 test top-1 | eval60 ECE |
|---|---|---|---|---|---|
| p5_h32_release (official) | v4, Phase 5 recipe | 0.567 | 0.534 / 0.912 | 0.294 | 0.085 |
| union_h64_cal_p6 (Phase 6) | union_v3, Phase 6 recipe, calibrated | 0.433 | 0.512 / 0.972 | 0.385 | 0.142 |
| union_h64_selwdl | union_v3, select by WDL | 0.350 | 0.511 / 0.958 | 0.382 | 0.183 |
| union_h64_selwdl_draw05 | + draw class weight 0.5 | **0.500** | **0.547** / 0.911 | 0.338 | 0.088 |
| union_h64_selwdl_domain | + domain weighting | 0.467 | 0.528 / 0.917 | 0.358 | 0.098 |
| union_h64_selwdl_pol025 | policy weight 0.25 | 0.400 | 0.515 / 0.967 | 0.379 | 0.155 |
| v4_h64_p6recipe | v4, Phase 6 recipe | 0.450 | 0.529 / 0.868 | 0.284 | 0.087 |
| union_h32_p5recipe | union_v3, Phase 5 recipe | 0.417 | 0.490 / 0.999 | 0.383 | 0.123 |

Findings:

- Recalibrating the Phase 6 model on val (temperature) does not recover top-1 (0.433, CE 1.035 -> 1.052) — it is a ranking/prior-shift problem, not a temperature problem. Val temperature calibration is itself good (v4 test ECE 0.039 vs Phase 5 0.035; eval60 ECE 0.088 vs 0.085).
- Selecting the checkpoint by WDL val loss with policy de-emphasised (`selwdl`) performs worse (0.350); adding a draw class weight of 0.5 recovers eval60 to 0.500 (meets the 0.45 gate). Against Phase 5 on eval60 the difference is not significant (paired exact p = 0.48; 11 Phase-5-only vs 7 draw05-only). On v4 test (7,064 positions) draw05 is 0.547 vs 0.534 (paired exact p = 0.065; 1,133 vs 1,046 disagreements) — statistically tied.
- Retraining with the Phase 5 recipe on union (`union_h32_p5recipe`, 0.417) or the Phase 6 recipe on v4 only (`v4_h64_p6recipe`, 0.450) still trails Phase 5 (0.567): the remaining gap is training-recipe/data-mix and data volume (union_v3 is 407k positions, Phase 5's recipe was tuned on v4), not model width (h32 vs h64).
- Convergence/overfitting: in every union run the best WDL-val checkpoint is the first or second checkpoint (epoch 0-1, step 100-200; val WDL log-loss 1.04-1.13) and val WDL log-loss rises afterwards (1.22-1.48 by epoch 5-7) while policy CE keeps improving — the WDL head overfits the broadcast-skewed validation set early. Training runs are short on CPU (6 epochs on 407k union rows: 54.6-62.9 s; v4 6 epochs: 24.8 s; h32 Phase 5 recipe 8 epochs: 135.3 s; see `artifacts/phase7/experiment_eval.json` for curves, seeds and checkpoint hashes).

## 4. Search-neural interaction

`artifacts/phase7/search_neural.json` (30 positions, node budgets 200/1000/3000/6000/12000, depths 1-6, plus option ablations at 6000/12000 nodes):

- The Phase 7 calibrated model (`union_h64_cal`) is **more stable** under search than the Phase 5 release: score volatility across node budgets 12.9 cp vs 22.3 cp, across depths 7.6 cp vs 16.3 cp, max depth score jump 17.0 cp vs 36.4 cp; 6k-vs-12k move agreement 0.633 (P5 0.767), mean |score delta| 6.0 cp (P5 6.9), sign-flip fraction 0.067 (P5 0.033). Static eval mean -11.1 cp vs P5 -3.4 cp.
- Search-option ablations (no_lmr, check_extension, policy_ordering, policy_topk8) at 6000/12000 nodes show small effects only: move agreement with default 0.833-1.0 and mean |score delta| 0-8.8 cp; the largest changes are Phase 5 at 6000 nodes (check_extension and policy options 0.833 agreement, 5.3-8.8 cp), while the Phase 7 model is 0.917-1.0 at both budgets. Defaults stay unchanged.
- Phase 6's inconsistent +88.7 Elo (6000 nodes) vs -36.3 Elo (12000 nodes) was **not** a search-instability artifact: the two 48-game matches shared only 24 paired games (`same_openings_and_colours` = false) with SPRT disabled; it is consistent with opening/sample noise. Phase 7 benchmarks therefore use 96 matched games per time control.

## 5. Grandmaster data recovery (GM-v4)

Artifact: `artifacts/phase7/gm_broadcast_v4/` (revision `nova-gm-broadcast-v4`, config `configs/phase7_gm_broadcast_v4.yaml`, config sha256 `4e073b68c457f0f73d6b88d0e2a7dceb1dcd1788bc2f9ffeec46787bc171b720`), manifest: `artifacts/phase7/gm_broadcast_v4/manifest.json`.

- Source: Lichess Broadcasts (CC-BY-SA-4.0), 71 source parquet files (year/month revisions, per-file sha256 in manifest); 931,021 rows scanned, 44,638 GM-vs-GM standard audited.
- Filters: both players titled GM at game time in the broadcast PGN header, standard variant, legal parse, result consistency. Quality: 3,719 contributing games (3,446 train / 156 val / 117 test), 837 unique players, 71.8% of player-sides with FIDE ID (canonical identity via FIDE ID linked by unique normalized name), median Elo 2599. Results 1,399-1,222-1,098 (W-D-L).
- 24 games from the 3,743 post-player-split set contributed no surviving position after cluster/duplicate filtering (not in `games_selected.jsonl`). Note the manifest `stats.selected_games` (6,869) is the count before the 3,126 player-split-conflict drops; `selected_after_player_split` = 3,743 and the audit reports 3,719 games.
- Positions: 288,929 total — 267,630 train / 12,272 val / 9,027 test; purpose masks per split (e.g. train: positional 110,657, tactical 86,152, strategic 80,568, gm_style/policy/wdl 267,630); opening/endgame stratified.
- Time controls: blitz 1,901, rapid 1,423, classical 94, bullet 2, unspecified 299 games.
- Integrity (`artifacts/phase7/gm_dataset_audit_v4.json`): all 3,719 PGNs parse, all legal, all result-consistent, mean 92.1 plies, clock annotation coverage 99.4%, eval annotation coverage 83.6%; 0 duplicate game hashes.
- Leakage: 0 player overlap (canonical identity keys), 0 FIDE ID overlap, 0 game-hash overlap, 0 FEN overlap across train/val/test.
- Title provenance limitation: GM titles come from the broadcast PGN header at game time; no offline historical FIDE title registry is available (recorded honestly in the manifest).
- GM-v4 was built as the Phase 7 data foundation but was **not yet used for the Phase 7 model experiments** (those used `union_v3` and `artifacts/phase5/data_gm_v4`); using it is a Phase 8 experiment.

## 6. GM-style evaluation

`artifacts/phase7/style_report.json`: frozen style test set of 7,774 positions with slices (positional 3,085; tactical 2,570; strategic 2,276; opening 853; quiet middlegame 3,878; tactical middlegame 1,941; quiet endgame 943; tactical endgame 159; eval-pressure slices). Soundness probe: 150 sampled positions, depth-4 Phase 5 release best move vs depth-3 child search, blunder ≥ 200 cp, inaccuracy ≥ 50 cp.

| style model | policy CE | top-1 | top-3 | top-5 | type acc | soundness blunder rate | inaccuracy rate | mean loss (cp) |
|---|---|---|---|---|---|---|---|---|
| phase3_style (in release) | 3.168 | 0.140 | 0.299 | 0.411 | 0.639 | 0.013 | 0.453 | 56.8 |
| gm_style_v2 (Phase 6) | 3.096 | 0.138 | 0.304 | 0.416 | 0.628 | 0.027 | 0.447 | 56.9 |
| gm_style_v3 (Phase 6, exp.) | 3.036 | 0.150 | 0.317 | 0.431 | 0.688 | 0.020 | 0.480 | 62.6 |

GM-v3 improves offline policy metrics and type accuracy, but soundness (blunder/inaccuracy/mean loss) is not better than the released Phase 3 style head; style heads stay experimental and are not promoted.

## 7. Playing-strength benchmarks vs Phase 5 release

Candidate: `artifacts/phase7/models/union_h64_selwdl_draw05/model_export.npz` (calibrated, eval60 top-1 0.500, gate ≥ 0.45 met, below Phase 5 0.567). Configs `configs/phase7_benchmark_*.yaml`, 96 matched games per time control against `release/NovaZero2_GMStyle`, max 120 plies.

96 games per time control, 12 matched openings x 8 games each (both colours for both engines), 120-ply cap, SPRT disabled during play and computed post hoc.

| time control | W / D / L | score | Elo vs Phase 5 (± 95% CI) | post-hoc SPRT (LLR) | mean / max move ms | forfeits / overruns | losses by category |
|---|---|---|---|---|---|---|---|
| 6000 nodes/move | 28 / 56 / 12 | 0.5833 | +58.5 ± 44.6 | accept_h1 (11.44) | 21.0 / 62.8 | 0 / 0 | positional 12, middlegame 8, endgame 4, white 8 / black 4 |
| 12000 nodes/move | 22 / 61 / 13 | 0.5469 | +32.7 ± 41.8 | accept_h1 (7.46) | 28.2 / 82.9 | 0 / 0 | positional 13, middlegame 12, endgame 1, white 1 / black 12 |
| 50 ms/move | 28 / 47 / 21 | 0.5365 | +25.4 ± 49.7 | accept_h1 (4.03) | 38.5 / 81.9 | 0 / 0 | positional 20, middlegame 15, endgame 6, tactical 1, white 6 / black 15 |
| 100 ms/move | 28 / 42 / 26 | 0.5104 | +7.2 ± 52.1 | continue (1.04) | 66.0 / 119.5 | 0 / 0 | positional 24, middlegame 21, endgame 5, tactical 2, white 14 / black 12 |
| pooled (descriptive) | 106 / 206 / 72 | 0.5443 | — | not an independent SPRT | — | — | — |

- The candidate beats or matches the Phase 5 release at every budget: three budgets reach post-hoc accept_h1 and 100 ms/move is not resolved (continue, +7.2 Elo). The gain shrinks as the time budget grows (+58.5 -> +32.7 -> +25.4 -> +7.2 Elo) and the confidence intervals are wide; the pooled 0.5443 over 384 games is a descriptive pool, not an independent test.
- Integrity: 0 time forfeits and 0 timing overruns at all four budgets (an overrun is a move slower than 1.5x the budget + 20 ms); peak move time is 62.8 ms at 6000 nodes and 119.5 ms at the 100 ms/move budget.
- Weakness profile: losses are dominated by positional and middlegame errors; opening losses are 0 in every match, tactical losses are 0-2 per match.
- Raw reports: `artifacts/phase7/benchmarks/final_p7_union_h64_draw05_*.json` (PGNs beside them); weakness categories: `artifacts/phase7/benchmark_analysis/final_p7_union_h64_draw05_*.json`; logs: `artifacts/phase7/logs/bench_phase7_*.log`.

Decision: no release promotion. The candidate meets the 0.45 WDL top-1 gate (0.500) but remains below Phase 5 on eval60 (0.567), and its playing-strength edge over Phase 5 is modest and narrows with longer time controls. Phase 5 `release/NovaZero2_GMStyle/` stays official; `union_h64_selwdl_draw05` stays experimental (`artifacts/phase7/promotion_decision.json`).

## 8. Decision, open items and next experiments

- **Decision:** no release promotion. Phase 5 `release/NovaZero2_GMStyle/` stays official; `union_h64_selwdl_draw05` and the other Phase 7 models remain experimental. Decision record: `artifacts/phase7/promotion_decision.json`. Experiment registry and hashes: `artifacts/phase7/experiment_registry.json`; consolidated results: `artifacts/phase7/results_summary.json` (assembled by `python3 -m novazero.phase7_summary` from the artifacts on disk).
- **Failed / inconclusive experiments:** `selwdl` (0.350) and `pol025` (0.400) fail the 0.45 gate; `domain` (0.467) and `v4_h64_p6recipe` (0.450) barely pass but trail Phase 5; temperature recalibration alone does not fix the Phase 6 regression; eval60 (n=60) has wide confidence intervals; Phase 6 6k/12k discrepancy traced to unmatched samples; search-option ablations inconclusive (no option changed moves materially).
- **Resource consumption:** Phase 7 training runs on CPU, 25-135 s each (6 epochs on union 407k rows: 55-63 s; v4: 25 s; h32 Phase 5 recipe 8 epochs: 135 s); diagnosis/eval ~23 s; GM-v4 build ~133 s; benchmarks recorded in section 7. Full GPU training still not run (no GPU in workspace).
- **Reproducibility:** all results are written by scripts from on-disk artifacts; seeds/configs/checkpoint sha256 are in `artifacts/phase7/experiment_eval.json` and `artifacts/phase7/experiment_registry.json`; GM-v4 manifest pins source file hashes and the build config hash.
- **Recommended next experiments (Phase 8):** train on the new `gm_broadcast_v4` combined with v4 and evaluate against the draw-weight/prior-calibration results; test prior-aware or balanced sampling instead of only class weights; longer GPU training (the config-driven `novazero.train` pipeline) with checkpoint recovery; evaluate on larger frozen sets than eval60; add Stockfish anchors for any candidate that passes neural gates; re-check style-head soundness before any style promotion.

## Artifacts index

- `artifacts/phase7/registry.json` — preservation registry (Phase 5/6 baselines)
- `artifacts/phase7/wdl_diagnosis.json`, `paired_eval.json`, `experiment_eval.json` — WDL regression diagnosis and controlled experiments
- `artifacts/phase7/search_neural.json` — search-neural interaction and option ablations
- `artifacts/phase7/style_report.json` — GM-style evaluation
- `artifacts/phase7/gm_dataset_audit_v3.json`, `gm_dataset_audit_v4.json`, `gm_broadcast_v4/` — GM data audit and new dataset
- `artifacts/phase7/models/*` — trained Phase 7 models with metrics, cards, checkpoints and exports
- `artifacts/phase7/benchmarks/`, `benchmark_analysis/` — benchmark reports and weakness categories
- `artifacts/phase7/experiment_registry.json`, `results_summary.json`, `promotion_decision.json` — final registry, summary and decision
- `configs/phase7_*.yaml` — diagnose, training and benchmark configs
- `tests/test_phase7.py` — Phase 7 regression tests
