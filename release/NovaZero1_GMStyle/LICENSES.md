# License audit — NovaZero1_GMStyle

Audited 2026-12-17T19:48:09+00:00.

| Component | License | Use in release | Status | Notes |
|---|---|---|---|---|
| NovaZero project code (Python + C++17 native engine) (Phase 4 / NovaZero1_GMStyle) | Not declared in repository | Bundled in release package (novazero/, native/) | action_needed | No LICENSE file existed in the workspace. Copyright remains with the project authors; choose and add a license before public redistribution. |
| Lichess/standard-chess-games (2024-01 shards 0-2 (Phase 3), 2024-02 shard 0 (Phase 4 sealed)) | CC0-1.0 | Training data for style head (Phase 3); sealed evaluation (Phase 4) | cleared | Dataset card declares license cc0-1.0; raw parquet is not bundled. |
| Maxlegrec/ChessFENS (chessfens-00000.parquet (Phase 1/2 smoke training)) | No license declared (Hugging Face dataset card has no license field) | Training source of the Phase 1/2 NNUE checkpoints bundled as weights | risk_flagged | License metadata is absent as of 2026-12-17. Raw data is not bundled, but the derived NNUE weights cannot be confirmed redistributable. Replace with a CC0-1.0 source (Lichess games + self-play) and retrain before public or commercial redistribution. |
| Stockfish 19 (external gauntlet opponent only) (sf_19 linux-x86-64-universal) | GPL-3.0 | Not bundled; downloaded under tools/stockfish for evaluation only | cleared_for_eval_only | Used as a separate process for testing; not linked with or shipped in the release. |
| python-chess (1.999) | GPL-3.0+ | Development/test tooling only (gauntlet, tests); not imported by release UCI runtime | cleared_for_tooling | Runtime UCI path imports numpy only; python-chess is not bundled. |
| numpy (2.4.6) | BSD-3-Clause (with bundled 0BSD/MIT/Zlib/CC0 components) | Runtime dependency (not bundled; user installs) | cleared |  |
| PyTorch / pyyaml / pyarrow / datasets (2.16.0+cpu / 6.0.4 / 26.0.1 / 5.2.0) | Apache-2.0/BSD-style; MIT; Apache-2.0; Apache-2.0 | Training and evaluation tooling only (not bundled, not needed at runtime) | cleared_for_tooling |  |

## Conclusion

Style head weights and evaluation data are CC0-based. The primary/secondary NNUE weights derive from a dataset with no declared license; they are flagged for replacement before public redistribution. External engines and tooling are not bundled.

## Bundled weight hashes

- primary: `artifacts/rl_smoke/promoted/model_export.npz` — `3e24926285f3053346de9a02fed3def862744b778c7a171a76898b281b24f8c2`
- secondary: `artifacts/smoke/model_export.npz` — `76ccb89b7c24faeda0e7eda1af4ecb90a9bdcd27e7167612a469757557946e20`
- style: `artifacts/phase3/style/style_net.npz` — `f48876852cb538387ae73d455cf8dee632491b52e7b40348854203bd73c25140`
