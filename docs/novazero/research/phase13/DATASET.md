# Phase 13 — Dataset Research, Manifests and Integrity

## Sources and cleaning

| dataset | rows | role | notes |
| --- | ---: | --- | --- |
| `artifacts/phase12/datasets/nnue_sf10/train.npz` | 407,451 | base train | Stockfish 19 depth 10 labels; 987 rows overlap eval sets and were removed from the expanded pool |
| `artifacts/phase3/human_dataset.npz` | 184,131 | extra train | FENs stored as numpy byte strings; decoded before validation (previous run skipped all 162,919 as "invalid" because of the `b'...'` representation) |
| `artifacts/phase6/gm_broadcast_v4`, `v1..v3`, `artifacts/phase5/data_gm_v1` | — | extra train | train splits only; val/test splits are excluded |
| `artifacts/phase13/datasets/expanded_sf10/train.npz` | **734,709** | final train | 734,709 unique FENs, all labelled SF depth 10, 0 leakage vs 11 eval files |
| `artifacts/phase13/datasets/test_b4_clean.npz` | 8,510 | clean test | `test_b4` (9,027) minus 517 rows present in the original Phase 12 train split |

Labels are side-to-move oriented Stockfish centipawns, clipped to +/-1500 cp, phase buckets by
material (opening / middlegame / endgame). The manifest
(`artifacts/phase13/datasets/expanded_sf10/manifest.json`) records teacher binary SHA-256
(`0f83d24c...da19`), label depth, row counts, `unique_fens == rows`, and per-file leakage
counts (all 0).

## Root causes found in Phase 12 data

1. **Test leakage**: 517 of 9,027 `test_b4` FENs appeared in the Phase 12 train split, and 470
   appeared in `gm_broadcast_v4` val. `test_b4_clean` fixes scoring; the expanded pool strips
   these rows so training never sees a frozen eval position.
2. **Silent FEN drop**: `human_dataset.npz` stores `fens` as fixed-width bytes
   (`dtype='S120'`). Stringifying yields `"b'rnbq...'"`, which fails `chess.Board` validation
   and silently dropped 162,919 rows in the first expanded build. `decode_fen()` in
   `experimental/phase13/tools/build_expanded.py` now decodes bytes directly; the rebuilt
   manifest reports `invalid_fen_skipped: 0`.
3. **Duplicate FENs in val**: 18,862 unique FENs across 18,871 val rows (9 duplicates). MAE
   is reported over all rows to stay comparable with the Phase 12 baseline.

## Phase 13 expanded manifest (summary)

```json
{"revision": "nz13-expanded-sf10-v2", "rows": 734709, "unique_fens": 734709,
 "invalid_fen_skipped": 0, "sf_error_skipped": 0,
 "base": {"rows_before_eval_filter": 407451, "rows": 406464, "dropped_eval_overlap": 987},
 "leakage_vs_eval_sets": {".../val.npz": 0, ".../test_v4.npz": 0, ".../test_b3.npz": 0,
 ".../test_b4.npz": 0, ".../gm_broadcast_v3/test.npz": 0, ".../gm_broadcast_v4/val.npz": 0,
 ".../gm_broadcast_v4/test.npz": 0, "...": 0}}
```

## Hash manifest

`python3 -m experimental.phase13.tools.hashes` writes
`artifacts/phase13/manifests/hashes.json` with SHA-256 and byte sizes for 108 files:
engine sources and binary, trainer/eval/benchmark scripts, `configs/phase13_*.yaml`, every
model `.nz13` and model card, datasets, audit/evals/benchmarks and `tests/test_phase13.py`.
Checkpoint hashes for each model are also stored in its `model_card.json` (`export_sha256`).
