# License audit — NovaZero4_GMStyle

Audited 2026-12-22.

| Component | License / provenance | Use in release | Status | Notes |
|---|---|---|---|---|
| `weights/nnue_phase15_e3_shared_mirror_h128.nz15` | Trained in this repository (Phase 15 `phase15_e3`) | Primary model weights | Original project artifact | Byte-identical copy of `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15` (SHA-256 `95c13d08...`). |
| Training data | `artifacts/phase14/datasets/sf12_wdl/train.npz` | Model training (not redistributed in this directory) | CC0 Lichess human games + Stockfish 19 depth-12 labels | Relabeled from `artifacts/phase13/datasets/expanded_sf10/train.npz`; provenance recorded in `artifacts/phase14/datasets/sf12_wdl/manifest.json`. |
| `engine/nz15` and Phase 15 engine source | This repository (`experimental/phase15/engine/`) | UCI runtime | Original project artifact | Built from repository source; SHA-256 `1b8a5594...`. |
| `NovaZero4_GMStyle` launcher | This repository | Serving wrapper | Original project artifact | Python 3 standard library only; verifies hashes before launching the engine. |
| `tools/verify_release.py` | This repository | Release verification | Original project artifact | Uses Python standard library and `python-chess`. |
| Tooling / test dependencies | Existing workspace environment | Verification only | Not redistributed | `python-chess`, NumPy, pytest, etc. are workspace dependencies. |
| Stockfish | GPLv3 (external teacher) | Offline label generation only | Not redistributed | Binary lives under ignored `tools/stockfish/`; generated labels, not the binary, are used for training. |

No third-party model weights, Maia weights, or external engine binaries are redistributed in the
NovaZero4_GMStyle release package. No repository-wide license file is established at the time of
this audit. Historical releases (`release/NovaZero1_GMStyle`,
`release/NovaZero2_GMStyle`, `release/NovaZero3_GMStyle`) were not modified and retain their own
`LICENSE_AUDIT.md` files.
