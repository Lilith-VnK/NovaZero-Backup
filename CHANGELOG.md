# Changelog

All user-facing changes to NovaZero are recorded here. Versioning follows the stable
release registry in `release/stable_release.json`.

## 4.0.0 — 2026-12-22

Promotion of the Phase 15 experimental candidate `phase15_e3` to the stable release
`NovaZero4_GMStyle`.

### Release

- Added `release/NovaZero4_GMStyle/` with the production nz15 engine
  (`engine/nz15`, sha256 `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623`)
  and the Phase 15 E3 model
  (`weights/nnue_phase15_e3_shared_mirror_h128.nz15`, NZ15NNU1, shared_mirror, ReLU,
  H128/H2=32, 114,881 parameters, sha256
  `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`).
- Added the self-contained UCI launcher `release/NovaZero4_GMStyle/NovaZero4_GMStyle`,
  runtime configuration `config/runtime.json`, `manifest.json` (schema
  `novazero_release_manifest_v3`), `checksums.sha256`, `MODEL_CARD.md`,
  `BUILD_INFO.md`, `LICENSE_AUDIT.md`, release-local `README.md`, and the verifier
  `tools/verify_release.py`.
- Updated `release/stable_release.json` and `configs/stable_release.yaml` to make
  `NovaZero4_GMStyle` v4.0.0 the official stable release; `NovaZero3_GMStyle` v3.0.0
  remains present and is recorded as `historical_preserved`.
- Archived the Phase 13 stable release snapshot under
  `reports/phase15_stable_promotion/previous_release_snapshot/` and recorded its
  SHA-256 hashes.
- Added `tests/test_phase15_stable_promotion.py` covering registry/config consistency,
  the runtime verifier, launcher UCI identity, corrupted model/binary handling, and
  release-manifest failure behavior.

### Engine and model

- Production engine built from `experimental/phase15/engine/` with `-O3 -std=c++17
  -march=x86-64-v3`, enabling AVX2/FMA paths in NNUE inference.
- NZ15NNU1 loader supports the shared-mirror layout (864 inputs) and keeps
  compatibility with legacy Phase 13/14 model formats.
- CounterMove move-ordering fix (dead in the Phase 14 engine) is enabled by default and
  controllable via the UCI option `CounterMove` (default 1; measured +13.6 Elo in a
  400-game ablation, 95% CI [−16.5, +43.7], not statistically significant).

### Verified results

- E3 vs Phase 13 stable, 400 fixed-node (6,000 nodes) games: 230-64-106, +95.2 Elo
  (95% CI [62.6, 128.3]).
- E3 vs clean Phase 14 E1, 400 games: +61.0 Elo [29.0, 93.5] on the same nz15 binary;
  +69.8 Elo [37.7, 102.3] against the nz14 binary.
- E3 vs Phase 14 E2, 400 games: +59.8 Elo [27.6, 92.2].
- E3 vs Phase 13 release nz13 binary, 400 games: +140.0 Elo [105.1, 175.9].
- Zero forfeits, illegal moves, and overruns across all matches.
- Release verifier: `PROMOTION_SUCCESS`; all nine checks pass.

### Documentation

- Added comprehensive root `README.md` covering overview, stable release, architecture,
  neural network, training, history, benchmarks, installation/usage, requirements,
  repository structure, testing, limitations, contribution, licensing, and roadmap.
- Added `docs/novazero/ARCHITECTURE.md`, `docs/novazero/TRAINING.md`,
  `docs/novazero/BENCHMARKS.md`, `docs/novazero/RELEASES.md`, this `CHANGELOG.md`, and
  `docs/novazero/PHASE15_STABLE_PUBLICATION_REPORT.md`.

## 3.0.0 — 2026-12-20

Stable promotion of the Phase 13 candidate `exp_hyb_h128` to
`release/NovaZero3_GMStyle/`.

- Hybrid NNUE with 1,728 inputs, H128/H2=32, ReLU, 225,601 parameters (NZ13HKP1),
  trained 12 epochs on 734,709 Stockfish-depth-10 rows.
- `release/NovaZero2_GMStyle/` preserved byte-for-byte and archived under
  `reports/phase13_stable_promotion/previous_release_snapshot/`.
- Stable registry and `configs/stable_release.yaml` updated to NovaZero3_GMStyle.
- Added release verifier `release/NovaZero3_GMStyle/tools/verify_release.py` and
  promotion report `reports/phase13_stable_promotion/FINAL_REPORT.md`.

## Phase 14 — 2026-12-20

Experimental phase only; **no promotion**.

- Rebuilt training data after a relabel defect: 734,709-row clean training set and
  18,871-row validation set, with six corrupted chunks reprocessed and re-merged.
- Frozen benchmark `artifacts/phase14/benchmarks/tactical_endgame_v1.json` (1,131 rows).
- Clean candidates: `clean_exp_hyb_h128_sf12` (statistically level with Phase 13,
  +7.6 Elo [−12.2, +27.4] at 6,000 nodes over 1,000 games) and `hyb2` (weaker,
  −105.7 Elo over 200 games).
- Search ablation `RFPMargin=110`: +19.7 Elo [−10.9, +50.5], not significant; no
  search default changed.

## Earlier phases

Phases 3–13 are documented in `docs/novazero/research/` and `PLAN.md`; early stable
releases `release/NovaZero1_GMStyle/` and `release/NovaZero2_GMStyle/` are preserved
in the repository.
