# Decisions

## Phase 13 stable promotion (2026-12-20): NovaZero3_GMStyle

- Official stable/primary release is now `release/NovaZero3_GMStyle/` (v3.0.0), serving the Phase 13 `exp_hyb_h128` model `weights/nnue_hkp_h128.nz13` (sha256 `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`) through the `NovaZero3_GMStyle` launcher and `config/runtime.json`; stable registry is `release/stable_release.json` and release config `configs/stable_release.yaml`.
- Previous `release/NovaZero2_GMStyle/` is preserved byte-for-byte in place and archived at `reports/phase13_stable_promotion/previous_release_snapshot/NovaZero2_GMStyle_phase5_snapshot.tar.gz` (sha256 `b7b7f3f43b089c6a7d779cff9585ad17c02498d03d4d9e7a8e9d53d69e6ef22b`). Verify with `python3 release/NovaZero3_GMStyle/tools/verify_release.py`; report is `reports/phase13_stable_promotion/FINAL_REPORT.md`.
- Phase 14 models remain experimental and are not the default model.

## Phase 14 (2026-12-20): no promotion

- Verified clean datasets: `artifacts/phase14/datasets/sf12_wdl/train.npz` (n=734709, sha256 `5e63e8e7...`) and `frozen_deep/val.npz` (n=18871, sha256 `c9dae1cc...`); 6 corrupted chunks were reprocessed and re-merged. Use only `artifacts/phase14/models_clean/` for clean conclusions; `artifacts/phase14/models/` predates the relabel fix.
- Frozen benchmark `artifacts/phase14/benchmarks/tactical_endgame_v1.json` (1131 rows, sha256 `1a9d1fbb...`) is the reference eval set (6000 nodes, child depth 14).
- Leading clean model `clean_exp_hyb_h128_sf12` is statistically level with Phase 13 `exp_hyb_h128` (1000 paired games: +7.6 Elo at 6000 nodes, +12.7 Elo at 12000 nodes; both CIs include 0). hyb2 is weaker in play (-105.7 Elo over 200 games). No search default changed; RFPMargin=110 was not significant.
- Before the 2026-12-20 Phase 13 stable promotion, the official release was `release/NovaZero2_GMStyle/`; no Phase 14 promotion was made. Verify with `python3 experimental/phase14/tools/verify_phase14.py` (checks 46479 baseline files plus Phase 14 artifacts/docs).
