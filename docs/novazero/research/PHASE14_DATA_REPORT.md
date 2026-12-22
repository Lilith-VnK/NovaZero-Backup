# Phase 14 Data Report

## Depth-12 relabeled training/validation sets

Source: `artifacts/phase13/datasets/expanded_sf10/train.npz`
(sha256 `2bac6c6e39d9fec9ad2215b028249eb9d4e5dd52a534c9e5f9e0f6c7d0949414`).

- Relabeling completed all 368 chunks (`artifacts/phase14/datasets/sf12_wdl/train_chunks`,
  368 `*.done.json`) with Stockfish depth 12 plus WDL labels.
- `p14-relabel-fix` reprocessed the 6 corrupted chunks and re-merged with `bad=0`
  (`artifacts/phase14/logs/relabel_fix.log`).
- Merged `artifacts/phase14/datasets/sf12_wdl/train.npz`: 734,709 rows, 242,455,186 bytes,
  sha256 `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b`
  (`train_manifest.json`).
- Merged `artifacts/phase14/datasets/frozen_deep/val.npz`: 18,871 rows,
  sha256 `c9dae1cc1e7ddc69225905738fd6bd9c173bd3792263524309aafc04afbdb897`
  (`val_manifest.json`).
- Frozen test sets from Phase 13 (manifests in `artifacts/phase14/datasets/frozen_deep/`):
  `test_v4` 7,064 rows, `test_b3` 7,774 rows, `test_b4_clean` 8,510 rows.

## Leakage audit

`artifacts/phase14/preservation/leakage_audit.json`: overlap with the 734,709-row training
set is 0 for `val`, `test_v4`, `test_b3`, and `test_b4_clean`. Train rows: 734,709; unique rows: 734,709.

## Provenance note

The pre-fix models in `artifacts/phase14/models/` were trained before/during the relabel
fix (`exp_hyb_h128_sf12` and `_wdl` on pre-fix train/val; `exp_hyb2_h128_sf12` on post-fix
train but pre-fix val; `exp_hyb2_h128_sf10` on the Phase 13 sf10 set). They are kept for
history and are not used for clean conclusions. All clean experiments use the verified
checkpoints under `artifacts/phase14/models_clean/`.

## Frozen benchmark

`artifacts/phase14/benchmarks/tactical_endgame_v1.json`: 1,131 rows (683 tactical, 448
endgame), sha256 `1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c`
(`benchmarks/manifest.json`). Built from frozen test splits only (stage1 depth 12, oracle
depth 16); evaluation runs at 6,000 nodes with child depth 14.
