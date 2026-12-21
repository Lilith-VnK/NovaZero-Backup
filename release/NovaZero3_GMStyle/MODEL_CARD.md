# Model card — NovaZero3_GMStyle (Phase 13 exp_hyb_h128)

## Identity

| Field | Value |
|---|---|
| Stable release | `NovaZero3_GMStyle` |
| Release version | `3.0.0` |
| Source phase | Phase 13 |
| Source candidate | `exp_hyb_h128` (not H256 and not a Phase 14 checkpoint) |
| Source path | `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13` |
| Release path | `weights/nnue_hkp_h128.nz13` |
| Model SHA-256 | `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4` |
| File size | 901,920 bytes |
| Model format | `NZ13HKP1` magic, format version 1, float32 little-endian |
| Runtime engine | `engine/nz13`, SHA-256 `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962` |
| Engine parameter | `NZ13_EVALFILE` or UCI `setoption name EvalFile value <path>` |

## Architecture

- Hybrid king-relative HalfKP-style NNUE trained in Phase 13 (`exp_hyb_h128`).
- Features: HalfKP-style, king bucket x 12 piece slots x 64 squares, two perspectives.
- `king_buckets = -1` (non-bucketed king features in this export), `hybrid = true`.
- Input size 1,728; hidden layer 1: 128; hidden layer 2: 32; output scale 100.0.
- Parameters: 225,601.
- Model card source: `artifacts/phase13/models/exp_hyb_h128/model_card.json`.
- Best training epoch: 10; best validation MAE: 139.94 cp; weight decay `1e-5`.

The `nnue.hpp` loader reads the 28-byte header (`NZ13HKP1`, version, input size, hidden sizes,
output scale) and then the float32 tensors. The header and byte length are validated by
`tools/verify_release.py`.

## Training data provenance

- Training configuration: `configs/phase13_expanded_hyb_h128.yaml`.
- Dataset revision: `nz13-expanded-sf10-v2`
  (`artifacts/phase13/datasets/expanded_sf10/manifest.json`), built from the Phase 13 expanded
  dataset pipeline with Stockfish 19 depth-10 evaluation labels and CC0 Lichess human-game
  positions. The dataset was not modified by this promotion.
- Maia was used only as an evaluation opponent/reference, never for training or distillation.

## Verification and benchmark evidence

- Phase 13 promotion recommendation:
  `artifacts/phase13/promotion_decision.json` (`promote_recommended`) and
  `artifacts/phase13/completion/promotion_decision.json`.
- H128 vs H256 large gauntlet
  (`artifacts/phase13/h128_vs_h256_large_gauntlet/RESULTS.md`, engine SHA-256 `81bd03d6...`):
  - 6,000 nodes, 1,000 games: H128 600-148-252, score 67.40%, +126.2 Elo
    (paired bootstrap 95% CI +105.6 to +146.4).
  - 12,000 nodes, 1,000 games: H128 595-160-245, score 67.50%, +127.0 Elo
    (paired bootstrap 95% CI +106.8 to +148.4).
  - 0 forfeits, 0 illegal moves, 0 overruns.
- Phase 13 eval quality (`artifacts/phase13/completion/analysis/model_comparison.json`):
  test_v4 MAE 154.51 cp, test_b3 MAE 124.16 cp, test_b4 MAE 126.79 cp.
- Candidate hash confirmed equal to the expected promotion hash before installation; the
  release package contains a byte-identical copy, verified by `tools/verify_release.py`.

## Intended use and limitations

- Intended as the primary stable NovaZero UCI engine/model for local play and benchmark use.
- The engine is CPU-only and single-threaded (`Threads` max 1); no policy head.
- Grandmaster-level playing strength is not claimed; no external rating calibration exists.
- Phase 14 models and benchmark results remain experimental and are not part of this release's
  serving configuration.
