# NovaZero Releases

NovaZero uses a versioned stable release registry plus a per-release manifest and
verifier. Historical releases are preserved byte-for-byte; promotion never overwrites
an earlier release directory.

## Current release

| Item | Value |
|---|---|
| Release | `NovaZero4_GMStyle` |
| Version | `4.0.0` |
| Directory | `release/NovaZero4_GMStyle/` |
| Source phase / candidate | Phase 15 / `phase15_e3` |
| Model | `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15` |
| Model SHA-256 | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` |
| Engine | `release/NovaZero4_GMStyle/engine/nz15` |
| Engine SHA-256 | `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623` |
| Manifest | `release/NovaZero4_GMStyle/manifest.json` (sha256 `21436e81f52588b4f9d22c95d19ab728bafa5bc596f05cba7dfe2c1d9f2caae6`) |
| Checksums | `release/NovaZero4_GMStyle/checksums.sha256` |
| Registry | `release/stable_release.json` |
| Registry config | `configs/stable_release.yaml` |
| Verification status | `PROMOTION_SUCCESS` (`reports/phase15_stable_promotion/runtime_verification.json`) |

## Release history

| Version | Directory | Source | Model | Status |
|---|---|---|---|---|
| 4.0.0 | `release/NovaZero4_GMStyle/` | Phase 15 `phase15_e3` | `nnue_phase15_e3_shared_mirror_h128.nz15` (NZ15NNU1) | **current stable** |
| 3.0.0 | `release/NovaZero3_GMStyle/` | Phase 13 `exp_hyb_h128` | `nnue_hkp_h128.nz13` (NZ13HKP1) | historical, preserved |
| — | `release/NovaZero2_GMStyle/` | Phase 5 | historical | historical, preserved |
| — | `release/NovaZero1_GMStyle/` | early baseline | historical | historical, preserved |

`release/stable_release.json` records `NovaZero4_GMStyle` as `official_release`,
`NovaZero3_GMStyle` under `previous_release` with `status: historical_preserved`, and
keeps the release history list. `configs/stable_release.yaml` mirrors the registry for
tooling.

Before promotion, NovaZero3_GMStyle was preserved in
`reports/phase15_stable_promotion/previous_release_snapshot/NovaZero3_GMStyle_phase13_snapshot.tar.gz`
(sha256 `2c3fbea9e3684e7a2bf2525ed21b59a1037f9df7ed5dae43f2a57e9cf10f514d`) and in
`reports/phase15_stable_promotion/previous_release_hashes.sha256`. The directory
`release/NovaZero3_GMStyle/` itself was not modified; its manifest SHA-256 remains
`9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b`.

## Promotion process

1. Confirm the candidate's model card, hashes, performance budget, and match evidence
   under `artifacts/phase15/` (or the relevant phase artifacts).
2. Build the production engine binary from the phase source with the production flag
   set (`g++ -O3 -std=c++17 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -pthread -o
   release/NovaZero4_GMStyle/engine/nz15 experimental/phase15/engine/uci.cpp`).
3. Copy the exact candidate model unchanged into the release weights directory and
   record both source and release SHA-256 values.
4. Write `config/runtime.json` with engine/model paths and hashes, the launcher
   identity, and environment variables.
5. Update `manifest.json` (schema `novazero_release_manifest_v3`), `checksums.sha256`,
   `release/stable_release.json`, and `configs/stable_release.yaml`.
6. Run the verifier:

   ```bash
   python3 release/NovaZero4_GMStyle/tools/verify_release.py \
     --report reports/phase15_stable_promotion/runtime_verification.json
   ```

   The verifier refuses to run under `python -O` and exits non-zero if any check fails.
   Its checks are: `files_and_manifest`, `model_and_runtime_config`,
   `stable_registry`, `previous_release_preserved`, `uci_handshake_wrapper`,
   `direct_engine_model_loading`, `perft`, `eval_search_legal_moves`, and
   `complete_games`.
7. Run the test suite, including `tests/test_phase15_stable_promotion.py`, and verify
   historical phase integrity scripts still pass.

## Release directory layout

```
release/NovaZero4_GMStyle/
├── NovaZero4_GMStyle                 # executable UCI launcher (Python 3)
├── BUILD_INFO.md                     # toolchain, compile flags, binary details
├── MODEL_CARD.md                     # model architecture, training, metrics
├── LICENSE_AUDIT.md                  # component provenance and licensing
├── README.md                         # release-local usage notes
├── config/runtime.json               # engine/model paths, hashes, launcher identity
├── engine/nz15                       # C++17 UCI engine binary
├── weights/nnue_phase15_e3_shared_mirror_h128.nz15
├── manifest.json                     # release manifest (files, hashes, metadata)
├── checksums.sha256                  # SHA-256 for release files (excluding manifest itself)
└── tools/verify_release.py           # integrity, protocol, perft, and game checks
```

## Launcher behaviour

Running the launcher:

```bash
release/NovaZero4_GMStyle/NovaZero4_GMStyle
```

reads `config/runtime.json`, verifies that `engine/nz15` and the model match their
recorded SHA-256 hashes (exiting with status 2 and a message on stderr on mismatch),
sets `NZ15_EVALFILE` to the model path, starts the engine, passes UCI commands through,
and emits `id name NovaZero4_GMStyle` plus stable identity lines in response to `uci`.
The launcher does not reference experimental paths outside `release/NovaZero4_GMStyle/`.

## Rollback

To return to the previous stable release without rewriting history:

1. Restore the registry values in `release/stable_release.json` and
   `configs/stable_release.yaml` to `NovaZero3_GMStyle` (the previous release's paths,
   hashes, and manifest SHA-256 are preserved in those files and in
   `reports/phase15_stable_promotion/previous_release_hashes.sha256`).
2. Optionally restore the archived directory from
   `reports/phase15_stable_promotion/previous_release_snapshot/NovaZero3_GMStyle_phase13_snapshot.tar.gz`
   after checking its SHA-256 (`2c3fbea9…f514d`); the live
   `release/NovaZero3_GMStyle/` directory is itself unchanged and can be verified in
   place.
3. Rerun `release/NovaZero3_GMStyle/tools/verify_release.py` and the Phase 13 test suite.
4. Do not delete `release/NovaZero4_GMStyle/`; keep it as a historical release.
