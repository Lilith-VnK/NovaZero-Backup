# NovaZero preservation backup

Generated 2026-12-20T14:41:02.676054+00:00 before the first backup commit. The working tree was not modified.

## Files in this folder

- `inventory.jsonl.gz` — every workspace file outside `.git/` and `backup/`: path, bytes, sha256, included/excluded status, category, LFS flag, exclusion rule.
- `checksums.sha256` — sha256 for all 14721 included files (`sha256sum -c backup/checksums.sha256`).
- `model_weights.sha256` — sha256 for all 214 model weight/checkpoint files.
- `exclusions.json` — exclusion rules and every excluded file with size, sha256 and exact reason.
- `summary.json` — counts and byte totals.

## Totals

- Workspace files inventoried: 54407 (8564.7 MB)
- Included in git: 14721 files (5165.9 MB), of which Git LFS: 663 files (4287.1 MB)
- Excluded: 39686 files (3398.7 MB)

## Phase 14 E1 model

`artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14` — 901920 bytes
sha256 `137d02c662c1e306d4497ceef167428b98564beb82cf4216bdf167f54428d93a` (expected `137d02c662c1e306d4497ceef167428b98564beb82cf4216bdf167f54428d93a`, match=True).

## Restore

```bash
git lfs install
git clone <repo-url> NovaZero
cd NovaZero
git lfs pull
sha256sum -c backup/model_weights.sha256
```

## Exclusions and acquisition

Third-party trees and caches are excluded to keep the repository within GitHub limits; every excluded file is listed in `exclusions.json` with its reason and sha256.

- **Lichess datasets included** are redistributable: `Lichess/standard-chess-games` (CC0-1.0, HF revision `de4e636eddf568a9394cc01fb0b9e1da04a6babf`) and the GM broadcast datasets derived from `Lichess/tournament-chess-games` (CC-BY-SA-4.0, revision `03e83b60448d1e648f84186c08a2763bac628cdd`, attribution Lichess). Per-dataset manifests in `artifacts/` carry the full provenance and the CC-BY-SA attribution notice.
- **Excluded ChessFENS smoke split** (`artifacts/data_smoke/*.npz`): `Maxlegrec/ChessFENS` declares no license. The manifest (`artifacts/data_smoke/manifest.json`), `configs/smoke.yaml` and parquet sha256 `ddce67ab8a226e225351696ce71344b1616956e7c155f0c82c08624579f982d7` are preserved so the split can be rebuilt locally with `novazero/data.py`. Note: the Phase 1/2 smoke models in `artifacts/smoke*` and `release/NovaZero1_GMStyle/` were trained on smoke rows; their license audit records the undeclared ChessFENS license.
- **Third-party tools**: `tools/lc0` is rebuilt by the preserved `tools/lc0/build_lc0.sh` (lc0 v0.32.1, protobuf v21.12, OpenBLAS v0.3.29, GPL-3.0). `tools/stockfish` (Stockfish GPL-3.0, upstream commit `84eda064146c`, binary sha256 `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`) is used only as a labeling oracle; the manifest in `artifacts/phase12/datasets/nnue_sf10/manifest.json` documents this.
- **Derived feature caches** (`*.npy` in `artifacts/phase13/features`, `artifacts/phase14/features`, and `artifacts/phase12/models/_features*`) are recomputed from the preserved datasets by the checked-in training scripts; only small metadata JSON files in the feature folders are kept.
- **Corrupted pre-fix dataset payloads** in `artifacts/phase14/datasets/corrupted_v1_*` are excluded; their manifests remain. Use the clean `artifacts/phase14/datasets/sf12_wdl` and `frozen_deep` datasets and `artifacts/phase14/models_clean/` (see `.mlai/DECISIONS.md`).
- **Redundant archive**: `artifacts/phase5/archive/phase5_ablations.tar.gz` is excluded because all 64 members are byte-identical to files kept unarchived under `artifacts/phase5/`.
- **Harness state**: `.mlai/learned/` is excluded by its own `.gitignore`; it holds transient local tool run records, not project content (kept on disk unchanged).

## GitHub LFS note

Tracked binaries use Git LFS (`4.29 GB`: 3.50 GB model weights/checkpoints and 0.78 GB datasets). GitHub Free includes 1 GiB of LFS storage; pushing this repository needs GitHub Pro/data packs with enough LFS storage, or a reduced LFS set.
