# NovaZero Phase 14 Report

## Summary and decision

Phase 14 rebuilt the data pipeline after a relabel defect, retrained three clean
candidates on verified data, benchmarked them on a frozen tactical/endgame set, and
compared them head-to-head against Phase 13's `exp_hyb_h128` (H128). Decision:
**no_promotion**. `release/NovaZero2_GMStyle/` (Phase 5) remains the official release and
was not modified; H128 remains the best experimentally validated candidate. Clean E1
(`exp_hyb_h128_sf12`) is the leading Phase 14 checkpoint but is statistically level with
H128 (1,000 games at 6,000 nodes: +7.6 Elo, 95% CI [-12.2, +27.4]; at 12,000 nodes:
+12.7 Elo, CI [-6.9, +32.4]). E3 (`hyb2`) is significantly weaker in play (-105.7 Elo over
200 games). Phase 14 is complete for the work run here, with external Stockfish/Maia
calibration of the clean retrains not run; those anchors for H128 remain from Phase 13.

## What changed and was implemented

- Relabel pipeline fix: 6 corrupted chunks reprocessed and re-merged (`bad=0`).
- Benchmark runner fixes in `experimental/phase14/tools/benchmarks14.py`: `go ` prefix in
  `UciCand.analyse` (workers previously hung on bare `nodes 6000`), and the
  `_W_CHILD_DEPTH` module global used by chunk workers; test added in
  `tests/test_phase14.py`.
- Clean training configs E1/E2/E3 under `configs/phase14_clean_*.yaml` writing to
  `artifacts/phase14/models_clean/`.
- Verification script aligned with the six documented report paths and clean checkpoints.
- Search ablation run (`configs/phase14_search_ablation.yaml`) and RFPMargin=110 match test.

## Data

Post-fix train.npz: 734,709 rows, sha256 `5e63e8e7...`; val.npz: 18,871 rows, sha256
`c9dae1cc...`; leakage overlap 0 vs val/test_v4/test_b3/test_b4_clean. Frozen benchmark
`tactical_endgame_v1.json`: 1,131 rows (683 tactical, 448 endgame), sha256 `1a9d1fbb...`.
Details: `PHASE14_DATA_REPORT.md`.

## Training

Three clean checkpoints (12 epochs, batch 4096, seed 14): E1 hybrid val MAE 153.21,
E2 hybrid+WDL 153.50, E3 hyb2 159.85; all match verified train/val hashes.
Details: `PHASE14_TRAINING_REPORT.md`.

## Benchmarks, search and strength

Frozen benchmark (6,000 nodes, child depth 14): H128 exact 50.04% / top-3 73.83% / cp loss
176.84; clean E1 49.34 / 71.97 / 206.50; E2 49.16 / 72.77 / 191.84; E3 48.10 / 71.35 /
154.05 (lowest cp loss). Search ablation: 8 variants; HistMalus=1 beats legacy; RFPMargin=110
best tactical exact (63.98%) but slightly worse endgame; its 400-game match was +19.7 Elo,
CI [-10.9, +50.5] (not significant), so no search default changed. Screens: E1 +30.3,
E2 +14.4, E3 -105.7 Elo vs H128. Confirmation (1,000 games each): +7.6 Elo at 6,000 nodes,
+12.7 Elo at 12,000 nodes, both CIs include 0, 0 anomalies. Full tables:
`PHASE14_SEARCH_REPORT.md`, `PHASE14_STRENGTH_REPORT.md`.

## What improved, what regressed, what failed

- Improved: data integrity (post-fix train/val), benchmark runner reliability, H128-shadowing
  clean retrain E1 at level strength, Hyb2 lowest benchmark cp loss.
- Regressed/not supported: E2 WDL did not improve validation loss (153.50 vs 153.21 for
  E1) or screen score (+14.4 vs +30.3 Elo); E3 hyb2 had lower benchmark exact/top-3 rates,
  higher validation MAE, and clearly worse match strength; RFPMargin=110 was not
  statistically significant.
- Failed experiments: pre-fix retrains (excluded from clean conclusions), missing-`go`
  benchmark pipeline (fixed), hyb2 strength hypothesis (rejected for promotion), WDL as a
  clean gain (no evidence), RFPMargin=110 as a proven improvement (inconclusive).

## Evidence and resources

Matches: `artifacts/phase14/matches/` (JSON, PGNs, UCI transcripts); benchmarks:
`artifacts/phase14/benchmarks/`; offline eval: `artifacts/phase14/eval/`; datasets:
`artifacts/phase14/datasets/`; models: `artifacts/phase14/models_clean/`; logs:
`artifacts/phase14/logs/`; baseline preservation: `artifacts/phase14/preservation/`;
verification: `artifacts/phase14/verification.json`. Full prior-phase tree preservation is checked against
`artifacts/phase14/preservation/prior_phase_tree_hashes.json`, derived deterministically
by `experimental/phase14/tools/build_preservation_manifest.py` from the task-start
`baseline_hashes.json` (46,479 recorded files, minus 1 excluded Phase-14 roadmap path
`docs/novazero/research/phase13_completion/PHASE14_ROADMAP.md`, plus 3 explicit extra
paths `README.md`, `pytest.ini`, `experimental/__init__.py` = 46,481). The reported
baseline count is 46,479 and the prior-phase tree count is 46,481; the difference is
exactly that exclusion plus those three extras. `verify_phase14.py` cross-checks the
manifest against the baseline (all 46,478 common hashes equal, no unexplained keys),
checks 27 pinned prior-phase files (`artifacts/phase10/audit.json`, all 22
`artifacts/phase10/benchmarks/*`, all 4 `artifacts/data_smoke/*`) against fixed sha256
values, and verifies those pins against pre-task checkpoint commit
`29f346cf4f670f2f4938ce64b0144cee91061a49` in `.git/mlai-checkpoints`. Reproducible
probe and match validation: `python3 -m experimental.phase14.tools.verify_evidence`
(results in `artifacts/phase14/validation/`, log `artifacts/phase14/logs/evidence_validation.log`).
Engine binary reproducible sha256 `469a917b...`; shared 16-vCPU workspace, 12 workers for
benchmark/matches, 12 training threads.

## Unverified / remaining

External Stockfish/Maia calibration of clean retrains was not run; no production promotion
performed; production serving defaults untouched.
