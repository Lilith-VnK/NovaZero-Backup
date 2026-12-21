# License audit — NovaZero3_GMStyle

Audited 2026-12-20.

| Component | License / provenance | Use in release | Status | Notes |
|---|---|---|---|---|
| `weights/nnue_hkp_h128.nz13` | Trained in this repository (Phase 13 `exp_hyb_h128`) | Primary model weights | Original project artifact | Byte-identical copy of `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13` (SHA-256 `bdcf16b4...`). |
| Training data | `nz13-expanded-sf10-v2` | Model training | CC0 Lichess human games + Stockfish 19 depth-10 labels | Dataset revision and provenance recorded in `artifacts/phase13/datasets/expanded_sf10/manifest.json`; dataset unchanged. |
| `engine/nz13` and Phase 13 engine source | This repository (`experimental/phase13/engine/`) | UCI runtime | Original project artifact | Byte-identical copy of verified binary SHA-256 `81bd03d6...`; source includes `cpuinfo`/`board.hpp` from the project. |
| `NovaZero3_GMStyle` launcher | This repository | Serving wrapper | Original project artifact | Python 3 standard library only; verifies hashes before launching the engine. |
| `tools/verify_release.py` | This repository | Release verification | Original project artifact | Uses Python standard library and `python-chess`. |
| Tooling / test dependencies | Existing workspace environment | Verification only | Not redistributed | `python-chess`, NumPy, pytest, etc. are workspace dependencies. |

No third-party model weights, Maia weights, or external engine binaries are redistributed in the
NovaZero3_GMStyle release package. The previous Phase 5 release `release/NovaZero2_GMStyle` was
not modified and retains its own `LICENSE_AUDIT.md`.
