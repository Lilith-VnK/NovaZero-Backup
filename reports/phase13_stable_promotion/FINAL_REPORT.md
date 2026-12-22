# NovaZero Phase 13 Stable Promotion — Final Report

Status: **PROMOTION_SUCCESS**

Promotion date (UTC): 2026-12-20  
Operator: ML AI Code workspace, authorized Phase 13 H128 promotion

## 1. Official release identity

### Previous official release (preserved)

| Field | Value |
|---|---|
| Release | `NovaZero2_GMStyle` |
| Phase | Phase 5 |
| Built | `2026-12-18T03:41:12+00:00` |
| Path | `release/NovaZero2_GMStyle` |
| Manifest SHA-256 | `eed7006b4f3cedb77646428a4975dec7f3b894168adc8d6830f458cd147fb905` |
| Recorded files | 32 files, 28,458,854 bytes |
| Primary model recorded in old manifest | `weights/nnue_primary.npz` SHA-256 `911d0d694bd3ad8adff92ec6a44a2f78f4510c5d9f8d6c6fd8adcd0018e8a9f7` |
| Preservation state | Untouched in place, byte-for-byte; archived separately |

### New stable official release

| Field | Value |
|---|---|
| Release | `NovaZero3_GMStyle` |
| Version | `3.0.0` |
| Status | `stable` (primary/official) |
| Path | `release/NovaZero3_GMStyle` |
| Phase / candidate | Phase 13 / `exp_hyb_h128` |
| Model | `weights/nnue_hkp_h128.nz13` |
| Model SHA-256 | `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4` |
| Model format | `NZ13HKP1`, format version 1, float32 |
| Engine | `engine/nz13` |
| Engine SHA-256 | `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962` |
| Stable registry | `release/stable_release.json` |
| Release config | `configs/stable_release.yaml` |
| Runtime config | `release/NovaZero3_GMStyle/config/runtime.json` |
| UCI serving entry point | `release/NovaZero3_GMStyle/NovaZero3_GMStyle` |
| Phase 14 default model | `false` — Phase 14 remains experimental |

## 2. Selected model verification (before promotion)

- Source candidate exists: `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13` (901,920 bytes).
- Recomputed SHA-256 matches expected exactly:
  `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`.
- Candidate identity is `exp_hyb_h128` in its model card; it is not `hyb_h128`
  (`01d208dc...`) and not H256 (`kb1_h256_e12`).
- Runtime model card metadata: `variant=exp_hyb_h128`, `hybrid=true`, `king_buckets=-1`,
  `in_size=1728`, `hidden=128`, `hidden2=32`, 225,601 parameters, output scale 100.0.
- File header validated as `NZ13HKP1`, version 1, input 1728, hidden 128/32, scale 100.0,
  byte length exactly 901,920 bytes. The Phase 13 `nz13` loader accepts the file via
  `NZ13_EVALFILE` and UCI `EvalFile`.
- Phase 13 evidence reviewed: `artifacts/phase13/promotion_decision.json`
  (`promote_recommended`), `artifacts/phase13/completion/promotion_decision.json`, and
  `artifacts/phase13/h128_vs_h256_large_gauntlet/RESULTS.md` (H128 67.40% / +126.2 Elo over
  1,000 games at 6,000 nodes; 67.50% / +127.0 Elo over 1,000 games at 12,000 nodes; engine
  SHA-256 `81bd03d6...`).
- Release model is a byte-identical copy of the source candidate, verified by
  `tools/verify_release.py`.

## 3. Previous release preservation verification

- Recorded the complete old release manifest and hashes before changes:
  - `reports/phase13_stable_promotion/previous_release_manifest.json`
  - `reports/phase13_stable_promotion/previous_release_hashes.sha256`
- Created a byte-for-byte archive snapshot:
  `reports/phase13_stable_promotion/previous_release_snapshot/NovaZero2_GMStyle_phase5_snapshot.tar.gz`
  SHA-256 `b7b7f3f43b089c6a7d779cff9585ad17c02498d03d4d9e7a8e9d53d69e6ef22b`,
  with `SHA256SUMS`.
- Extracted the archive to a temporary directory and verified all 32 recorded file hashes
  with `sha256sum -c`; extracted tree compared with `diff -r` to
  `release/NovaZero2_GMStyle` as identical (`SNAPSHOT_IDENTICAL`).
- `release/NovaZero2_GMStyle` itself was not modified, deleted, renamed or overwritten.
  - Manifest SHA-256 is still `eed7006b4f3cedb77646428a4975dec7f3b894168adc8d6830f458cd147fb905`.
  - All 23 manifest-listed old release files match their recorded hashes.
  - All 32 disk files match the recorded snapshot and archive member hashes.
- Phase 14 verification: `baseline_checked=46479`, mismatches `0`, missing `0`;
  `prior_phase_tree_checked=46481`, mismatches `0`, missing `0`, unlisted `0`.
- The Phase 14 preservation allowlist was extended only with the new authorized promotion
  paths (`release/NovaZero3_GMStyle/`, `release/stable_release.json`,
  `configs/stable_release.yaml`, `tests/test_phase13_stable_promotion.py`); no historical
  baseline hash or old-release file was changed.

## 4. Exact files added or modified

### Added

Release package `release/NovaZero3_GMStyle/`:

- `release/NovaZero3_GMStyle/NovaZero3_GMStyle` — stable UCI launcher
- `release/NovaZero3_GMStyle/config/runtime.json` — serving configuration
- `release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13` — promoted model
- `release/NovaZero3_GMStyle/engine/nz13` — verified Phase 13 engine binary
- `release/NovaZero3_GMStyle/tools/verify_release.py` — integrity/runtime verifier
- `release/NovaZero3_GMStyle/manifest.json` — release manifest
- `release/NovaZero3_GMStyle/README.md`
- `release/NovaZero3_GMStyle/MODEL_CARD.md`
- `release/NovaZero3_GMStyle/LICENSE_AUDIT.md`

Stable registry and configuration:

- `release/stable_release.json`
- `configs/stable_release.yaml`

Tests:

- `tests/test_phase13_stable_promotion.py`

Promotion evidence and preservation records:

- `reports/phase13_stable_promotion/previous_release_manifest.json`
- `reports/phase13_stable_promotion/previous_release_hashes.sha256`
- `reports/phase13_stable_promotion/previous_release_snapshot/NovaZero2_GMStyle_phase5_snapshot.tar.gz`
- `reports/phase13_stable_promotion/previous_release_snapshot/SHA256SUMS`
- `reports/phase13_stable_promotion/runtime_verification.json`
- `reports/phase13_stable_promotion/FINAL_REPORT.md`

### Modified

- `artifacts/phase14/preservation/prior_phase_tree_hashes.json` — added the four new
  promotion paths to `exclude`; `n`, all 46,481 hashes and `baseline_excluded_paths` are
  unchanged.
- `experimental/phase14/tools/build_preservation_manifest.py` — matching `EXCLUDE` additions.
- `artifacts/phase14/verification.json` — rewritten by running the existing Phase 14
  verifier (`all_ok: true`); only its verification timestamp changed.

### Explicitly not modified

- `release/NovaZero2_GMStyle/` (all files unchanged; snapshot verified byte-for-byte).
- `release/NovaZero1_GMStyle/`.
- `artifacts/phase13/` models, datasets, benchmarks and verification records.
- `artifacts/phase14/models/`, `artifacts/phase14/models_clean/`, Phase 14 benchmark data and
  results.
- No Phase 14 E1 vs E2 head-to-head was started.

## 5. Test results and exit codes

All checks below were run in this workspace; results from the final verification pass are
recorded in `reports/phase13_stable_promotion/runtime_verification.json`.

| Check | Command | Result |
|---|---|---|
| Baseline full suite before promotion | `python3 -m pytest -q` | exit `1`: `176 passed, 2 failed` (pre-existing) |
| Release runtime verification | `python3 release/NovaZero3_GMStyle/tools/verify_release.py --report reports/phase13_stable_promotion/runtime_verification.json` | exit `0`: all 9 checks `true`, `PROMOTION_SUCCESS` |
| Promotion + Phase 13/14 targeted tests | `python3 -m pytest tests/test_phase13_stable_promotion.py tests/test_phase13.py tests/test_phase13_completion.py tests/test_phase14.py -q` | exit `0`: `42 passed` |
| Full suite after promotion | `python3 -m pytest -q` | exit `1`: `179 passed, 2 failed` (same two pre-existing failures) |
| Phase 13 verification | `python3 experimental/phase13/tools/verify_completion.py` | exit `0`: `all_ok: true`, baseline 867, matches 9, anchors 3, maia games 300 |
| Phase 14 verification | `python3 experimental/phase14/tools/verify_phase14.py` | exit `0`: `all_ok: true`, baseline checked 46479 / mismatches 0 / missing 0, prior tree checked 46481 / mismatches 0 / missing 0 / unlisted 0 |

Pre-existing failures, present in the baseline run before any promotion changes and still
failing unchanged:

- `tests/test_phase4_release.py::test_release_manifest_and_uci`
- `tests/test_phase5.py::test_phase5_release_manifest_and_uci`

Both fail because generated `__pycache__` files exist inside the historical release
directories and are reported as unlisted by the old release verifiers. They were not
modified or removed during this promotion (historical release preservation requirement).

## 6. Runtime model-loading and functional evidence

### UCI handshake through the stable serving entry point

Command: `release/NovaZero3_GMStyle/NovaZero3_GMStyle` (input `uci`, `isready`, `eval`).

```text
id name NovaZero3_GMStyle
id author NovaZero Phase 13
option name Hash type spin default 64 min 1 max 4096
option name Threads type spin default 1 min 1 max 1
option name EvalFile type string default /vercel/sandbox/repo/release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13
info string StableRelease NovaZero3_GMStyle
info string StablePhase 13
info string StableModel exp_hyb_h128
info string ModelSHA256 bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4
uciok
readyok
NNUE eval 35
```

- Launcher verifies both engine and model SHA-256 before starting the engine; mismatch exits
  with status 2.
- `eval` from startpos reports `NNUE eval 35` through both the launcher and direct engine
  invocation with `NZ13_EVALFILE=<release>/weights/nnue_hkp_h128.nz13`.
- Direct engine invocation confirms the same loaded model (`EvalFile` path resolves to the
  bundled model) and returns `bestmove e2e4` at 500 nodes.

### Move generation (perft)

| Position | Depth 1 | Depth 2 | Depth 3 | Expected |
|---|---:|---:|---:|---|
| Start position | 20 | 400 | 8,902 | 20 / 400 / 8,902 |
| Kiwipete | 48 | 2,039 | 97,862 | 48 / 2,039 / 97,862 |

### Position evaluation and search

| Position | Eval (cp) | Best move | Search info | Legal |
|---|---:|---|---|---|
| `startpos` | 35 | `e2e4` | depth 2, seldepth 3, cp 60, nodes 113 | yes |
| Italian opening after 1.e4 e5 2.Nf3 Nc6 3.Bc4 | -15 | `g7g5` | depth 2, seldepth 4, cp 1, nodes 245 | yes |
| Mate-in-one `6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1` | 581 | `e1e8` | depth 1, score mate 1, nodes 42 | yes |

All returned moves were validated against `python-chess` legal move generation.

### Complete games

| Game | Opening | Plies | Termination | Result | Illegal moves | Exit code |
|---|---|---:|---|---|---:|---:|
| Self-play startpos | none | 118 | `game_over` | `0-1` | 0 | 0 |
| Self-play Italian | 1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 | 49 | `game_over` | `1-0` | 0 | 0 |

No crashes, illegal moves, corrupted weights or configuration inconsistencies were observed.

## 7. Final release manifest

- Path: `release/NovaZero3_GMStyle/manifest.json`
- Manifest SHA-256: `367523a993ada5c1907681f5ef2c3f250ce8ad73d6da6e95f0da0a3ffc6252fa`
- Stable registry `release/stable_release.json` points to this manifest and records its
  SHA-256; the registry reports `official_release = release/NovaZero3_GMStyle`,
  `source_candidate = exp_hyb_h128`, `phase14_experimental_default = false`.

Key manifest contents:

```json
{
 "name": "NovaZero3_GMStyle",
 "release_version": "3.0.0",
 "status": "stable",
 "phase": "Phase 13",
 "source_phase": 13,
 "source_candidate": "exp_hyb_h128",
 "promoted_utc": "2026-12-20T18:51:25Z",
 "verified_utc": "2026-12-20T18:52:51Z",
 "model": {
  "path": "weights/nnue_hkp_h128.nz13",
  "sha256": "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4",
  "format": "nz13",
  "bytes": 901920,
  "source": "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13",
  "source_model_card": "artifacts/phase13/models/exp_hyb_h128/model_card.json",
  "architecture": {
   "magic": "NZ13HKP1",
   "format_version": 1,
   "variant": "exp_hyb_h128",
   "hybrid": true,
   "king_buckets": -1,
   "in_size": 1728,
   "hidden": 128,
   "hidden2": 32,
   "out_scale": 100.0,
   "params": 225601,
   "best_epoch": 10,
   "best_val_mae_cp": 139.94
  }
 },
 "engine": {
  "path": "engine/nz13",
  "sha256": "81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962",
  "bytes": 141552,
  "protocol": "uci",
  "source_phase": 13
 },
 "runtime_config": "config/runtime.json",
 "launcher": "NovaZero3_GMStyle",
 "uci_id_name": "NovaZero3_GMStyle",
 "default_model": "weights/nnue_hkp_h128.nz13",
 "phase14_experimental_default": false,
 "previous_release": {
  "name": "NovaZero2_GMStyle",
  "path": "release/NovaZero2_GMStyle",
  "phase": "Phase 5",
  "status": "historical_preserved",
  "manifest_sha256": "eed7006b4f3cedb77646428a4975dec7f3b894168adc8d6830f458cd147fb905",
  "file_count_recorded": 32,
  "snapshot": "reports/phase13_stable_promotion/previous_release_snapshot/NovaZero2_GMStyle_phase5_snapshot.tar.gz",
  "snapshot_sha256": "b7b7f3f43b089c6a7d779cff9585ad17c02498d03d4d9e7a8e9d53d69e6ef22b"
 },
 "verification": {
  "status": "PROMOTION_SUCCESS",
  "all_ok": true,
  "report": "reports/phase13_stable_promotion/runtime_verification.json",
  "summary": {
   "files_and_manifest": true,
   "model_and_runtime_config": true,
   "stable_registry": true,
   "previous_release_preserved": true,
   "uci_handshake_wrapper": true,
   "direct_engine_model_loading": true,
   "perft": true,
   "eval_search_legal_moves": true,
   "complete_games": true
  }
 }
}
```

Release file hashes recorded in the manifest:

| File | Bytes | SHA-256 |
|---|---:|---|
| `LICENSE_AUDIT.md` | 1,640 | `7607da1446f71f735dd2cd39c04b16a3a334a81f2e23033162a9f6baf6046782` |
| `MODEL_CARD.md` | 3,392 | `6c97c67c87eb0e5cfd21071482c438eaba56ba92befe47e3cb933a07f64361d7` |
| `NovaZero3_GMStyle` | 3,342 | `63216e03474f7eeca5a3f3b590c9ee7592d7d096d23787347322d03acf8ad4be` |
| `README.md` | 2,108 | `44e61d3cb6b91cf8e47e9262831bd599ce8f46ba1932aefd4dbcd06c6e33e9c5` |
| `config/runtime.json` | 1,861 | `9f91a78c6308b89ce7462ffff169fffea83d22a3e6b98a384608f16cdd2b26f2` |
| `engine/nz13` | 141,552 | `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962` |
| `tools/verify_release.py` | 24,027 | `b15a1a65a47242e16d4b46982f079c10a708503086d71913ba294dc071fcf979` |
| `weights/nnue_hkp_h128.nz13` | 901,920 | `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4` |

## 8. Remaining limitations

- Two pre-existing tests (`test_phase4_release.py::test_release_manifest_and_uci` and
  `test_phase5.py::test_phase5_release_manifest_and_uci`) remain red because generated
  `__pycache__` files exist in the historical release directories; these files were present
  before promotion and were deliberately left untouched to preserve the old release
  byte-for-byte.
- The bundled `engine/nz13` binary still reports `id name NovaZero13-Experimental` when
  invoked directly (its original Phase 13 binary identity); the official serving entry point
  `release/NovaZero3_GMStyle/NovaZero3_GMStyle` wraps the same verified binary and reports
  `NovaZero3_GMStyle` plus the Phase 13 `exp_hyb_h128` identity and model SHA-256.
- `artifacts/phase14/verification.json` was rewritten by the Phase 14 verifier run
  (`all_ok: true`); only its timestamp changed relative to the starting checkpoint.
- No human rating calibration or external tournament validation was performed; strength
  evidence is the previously recorded Phase 13 H128 gauntlet and evaluation artifacts.
- Phase 14 models remain experimental; the Phase 14 E1 vs E2 head-to-head was not started.
