# Decisions

## Phase 14 (2026-12-20): no promotion

- Verified clean datasets: `artifacts/phase14/datasets/sf12_wdl/train.npz` (n=734709, sha256 `5e63e8e7...`) and `frozen_deep/val.npz` (n=18871, sha256 `c9dae1cc...`); 6 corrupted chunks were reprocessed and re-merged. Use only `artifacts/phase14/models_clean/` for clean conclusions; `artifacts/phase14/models/` predates the relabel fix.
- Frozen benchmark `artifacts/phase14/benchmarks/tactical_endgame_v1.json` (1131 rows, sha256 `1a9d1fbb...`) is the reference eval set (6000 nodes, child depth 14).
- Leading clean model `clean_exp_hyb_h128_sf12` is statistically level with Phase 13 `exp_hyb_h128` (1000 paired games: +7.6 Elo at 6000 nodes, +12.7 Elo at 12000 nodes; both CIs include 0). hyb2 is weaker in play (-105.7 Elo over 200 games). No search default changed; RFPMargin=110 was not significant.
- Official release remains `release/NovaZero2_GMStyle/`; no production promotion. Verify with `python3 experimental/phase14/tools/verify_phase14.py` (checks 46479 baseline files plus Phase 14 artifacts/docs).
