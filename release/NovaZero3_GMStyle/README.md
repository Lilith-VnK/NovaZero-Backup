# NovaZero3_GMStyle

Stable official NovaZero release. This is the primary serving release and its default model is
the verified Phase 13 candidate `exp_hyb_h128`.

- Release: `NovaZero3_GMStyle` (version `3.0.0`)
- Model: `weights/nnue_hkp_h128.nz13`
- Model SHA-256: `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`
- Source candidate: `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13`
- Engine: `engine/nz13` (Phase 13 UCI runtime, SHA-256 `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962`)
- Previous official release, preserved byte-for-byte: `release/NovaZero2_GMStyle`
- Stable registry: `release/stable_release.json`

## Run

```bash
release/NovaZero3_GMStyle/NovaZero3_GMStyle
```

The launcher verifies the engine and model hashes, resolves the bundled model to an absolute
path, exports `NZ13_EVALFILE`, and runs the verified engine. Its UCI handshake reports:

```text
id name NovaZero3_GMStyle
info string StableRelease NovaZero3_GMStyle
info string StablePhase 13
info string StableModel exp_hyb_h128
info string ModelSHA256 bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4
```

The direct engine entry point is also supported:

```bash
NZ13_EVALFILE="$PWD/release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13" \
  release/NovaZero3_GMStyle/engine/nz13
```

## Contents

- `NovaZero3_GMStyle`: stable UCI launcher
- `config/runtime.json`: model, engine, hash, identity and environment serving configuration
- `weights/nnue_hkp_h128.nz13`: promoted Phase 13 `exp_hyb_h128` NNUE weights
- `engine/nz13`: verified Phase 13 UCI engine binary
- `tools/verify_release.py`: release integrity and runtime verification
- `manifest.json`: release manifest with file hashes and verification results;
  `manifest.json` excludes itself from `release_files` to avoid a circular self-hash
  (`manifest_self_hash_excluded: true`), and its SHA-256 is recorded in
  `release/stable_release.json` as `manifest_sha256` and in each verification report
- `MODEL_CARD.md`: architecture, provenance and benchmark evidence
- `LICENSE_AUDIT.md`: component and data provenance

## Verify

```bash
python3 release/NovaZero3_GMStyle/tools/verify_release.py \
  --report reports/phase13_stable_promotion/post_promotion_verification.json
```

Phase 14 models remain experimental and are not the default or stable model.
