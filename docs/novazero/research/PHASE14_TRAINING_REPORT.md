# Phase 14 Training Report

Clean retrains used only the verified post-fix train/val sets (same sha256 for all three):
train `5e63e8e7...`, val `c9dae1cc...`.

Configs: `configs/phase14_clean_e1_hybrid_h128_sf12.yaml`,
`configs/phase14_clean_e2_hybrid_h128_sf12_wdl.yaml`,
`configs/phase14_clean_e3_hyb2_h128_sf12.yaml`.
Training: 12 epochs, batch 4096, lr 0.002, Huber beta 2, seed 14, threads 12.
Logs: `artifacts/phase14/logs/train_clean_*.log` (job log ended `TRAIN_CLEAN_ALL_DONE`).

| Clean checkpoint | Arch | Best val MAE (cp) | Epoch | Test MAE (v4/b3/b4_clean) | nnue sha256 (prefix) |
|---|---|---|---|---|---|
| `clean_exp_hyb_h128_sf12` (E1) | hybrid | 153.21 | 12 | 170.93 / 136.70 / 145.89 | `137d02c6...` |
| `clean_exp_hyb_h128_sf12_wdl` (E2) | hybrid + WDL λ=0.1 | 153.50 | 12 | 169.98 / 135.58 / 144.17 | `24b15536...` |
| `clean_exp_hyb2_h128_sf12` (E3) | hyb2 | 159.85 | 3 | 181.04 / 141.72 / 153.48 | `879b489f...` |

Model cards record matching train/val source hashes, nnue and model.pt sha256; verification
script checks the `.nz14` hashes. Full offline test results are in
`artifacts/phase14/eval/offline_clean_*.json`.

WDL weighting (E2) and the wider hyb2 input layer (E3) both produced higher validation MAE
than E1; E3's wider features did not improve validation loss.
