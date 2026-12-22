# License audit — NovaZero2_GMStyle

Audited 2026-12-18T03:41:12+00:00.

| Component | License | Use in release | Status | Notes |
|---|---|---|---|---|
| NovaZero project code (Python + C++17 native engine) | Not declared in repository | Bundled runtime and native library | action_needed | Add a project LICENSE before public redistribution. |
| Lichess/standard-chess-games (CC0-1.0) | CC0-1.0 | Phase 5 primary/secondary NNUE training data (4 shards, 2024-01/2024-02) | cleared | Dataset card declares cc0-1.0; raw parquet is not bundled. Phase 5 weights are trained only on CC0 data (no ChessFENS rows). |
| Phase 3 style head weights | Derived from CC0 Lichess data | Bundled style_head.npz | cleared | Same CC0 Lichess source; no ChessFENS rows. |
| Stockfish 19 (evaluation opponent only) | GPL-3.0 | Not bundled; external process for matches | cleared_for_eval_only | Not linked or shipped. |

## Bundled weight hashes

- primary: `weights/nnue_primary.npz` — `911d0d694bd3ad8adff92ec6a44a2f78f4510c5d9f8d6c6fd8adcd0018e8a9f7`
- secondary: `weights/nnue_secondary.npz` — `697c421e88482d0fa7ff0d2bf1aad87e0c68a1bb8f975560414dd8e0f98bff4f`
- style: `weights/style_head.npz` — `f48876852cb538387ae73d455cf8dee632491b52e7b40348854203bd73c25140`
