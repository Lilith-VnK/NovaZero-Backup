# NovaZero Phase 15 — Stable Publication Report

Date: 2026-12-22 (UTC)

This report records the promotion of the Phase 15 candidate `phase15_e3` to the stable
release `NovaZero4_GMStyle` (v4.0.0), the documentation delivered with it, and the
state of publication to GitHub. GitHub publication is **not complete**: the local
release commit exists, but the push was blocked by the workspace approval control
because autopilot was active with no approver present (see §13). All local verification
passed before that point.

## 1. Stable release identity

- Release: `NovaZero4_GMStyle`, version `4.0.0`, status `stable`
- Source phase: Phase 15; source candidate: `phase15_e3`
- Architecture: `shared_mirror` NNUE, ReLU, H128 / H2=32, 864 shared inputs,
  114,881 parameters
- Model format: `NZ15NNU1` (header version 1, layout 2, activation 0, scale 100)
- Stable registry: `release/stable_release.json`
  (`official_release = release/NovaZero4_GMStyle`, `verification_status = PROMOTION_SUCCESS`)
- Registry mirror: `configs/stable_release.yaml`
- Previous release: `NovaZero3_GMStyle` v3.0.0, status `historical_preserved`

## 2. Exact model and binary paths

- Engine: `release/NovaZero4_GMStyle/engine/nz15`
  (source: `experimental/phase15/engine/uci.cpp` and headers; built with
  `g++ -O3 -std=c++17 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -pthread`)
- Model: `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15`
  (exact copy of
  `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15`)
- Launcher: `release/NovaZero4_GMStyle/NovaZero4_GMStyle`
- Runtime config: `release/NovaZero4_GMStyle/config/runtime.json`
- Manifest: `release/NovaZero4_GMStyle/manifest.json` (schema
  `novazero_release_manifest_v3`, 11 file entries, `manifest_self_hash_excluded: true`)
- Checksums: `release/NovaZero4_GMStyle/checksums.sha256`
- Verifier: `release/NovaZero4_GMStyle/tools/verify_release.py`
- Model card / build info / license audit / release README:
  `release/NovaZero4_GMStyle/{MODEL_CARD.md,BUILD_INFO.md,LICENSE_AUDIT.md,README.md}`

## 3. SHA-256 hashes

| File | SHA-256 | Bytes |
|---|---|---:|
| `release/NovaZero4_GMStyle/engine/nz15` | `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623` | 154,896 |
| `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15` | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` | 459,560 |
| `release/NovaZero4_GMStyle/manifest.json` | `21436e81f52588b4f9d22c95d19ab728bafa5bc596f05cba7dfe2c1d9f2caae6` | — |
| `release/NovaZero4_GMStyle/checksums.sha256` | `ac476d70dfd97402bba536a6020802aa770cc74c45b6a70207267fc76bf21f29` | 771 |
| `release/NovaZero4_GMStyle/NovaZero4_GMStyle` | `cd499d06997bf241a58cce2d4f307dd9c01d3bda515a5551455d97804f4e0737` | 3,340 |
| `release/NovaZero4_GMStyle/config/runtime.json` | `3f5c4de5a372f05fa2cdfc23c5be0e1b1630a5a2daf6105b4ccf58d644642d33` | 1,551 |
| `release/NovaZero4_GMStyle/tools/verify_release.py` | `f15c5f7b405e75ff80809a6180457fef7707edcd09e553a0017a5acb2092059d` | 28,224 |

Model card (`MODEL_CARD.md`, `d2789c94399b22f15b9c1fb99ff9dddcf936959a95ca7d4d1547a22f17f3bdb1`),
build info (`BUILD_INFO.md`, `1c77c8046e398aff1d8fc641795689a58925d045d6193b22956cf61bf3dee3a3`),
license audit (`LICENSE_AUDIT.md`, `e7642df6ba6f36c1558202ea252b639244c0d6f0cee2a15736a3c7b229e71187`),
and release README (`README.md`, `8f7fd68de21f77fb293bd773026e6348b48a0760356daeee4526013216de2ea0`)
are listed in `checksums.sha256`.

## 4. Release verification results

Commands run on the final tree before commit:

- `python3 release/NovaZero4_GMStyle/tools/verify_release.py --report reports/phase15_stable_promotion/runtime_verification.json`
  — exit 0, `status: PROMOTION_SUCCESS`, `all_ok: true`; all nine checks true:
  `files_and_manifest`, `model_and_runtime_config`, `stable_registry`,
  `previous_release_preserved`, `uci_handshake_wrapper`,
  `direct_engine_model_loading`, `perft`, `eval_search_legal_moves`,
  `complete_games`.
- `python3 -m pytest -q` — `209 passed in 62.49s`, exit 0.
- `python3 experimental/phase15/tools/verify_phase15.py` — PASS, exit 0 (baselines,
  Phase 15 artifacts, model hashes, matches, UCI, and stable-release checks).
- `python3 experimental/phase13/tools/verify_completion.py` — exit 0
  (`all_ok: true`, 867 baseline entries, 9 matches, 3 anchors, 300 MAIA games).
- `python3 experimental/phase14/tools/verify_phase14.py` — exit 1; expected drift
  because its baseline manifest predates Phase 15: it reports the rewritten root
  `README.md` and earlier `experimental/phase13/tools/match_v2.py` change as baseline
  mismatches and 215 new Phase 15 files as unlisted; its Phase 13/14 checks
  (`phase13_ok`, `evidence_ok`, `phase14_artifacts_ok`, `leakage_ok`,
  `deliverables_ok`) remain true. It was not modified.
- UCI launcher session
  (`printf 'uci\nisready\nucinewgame\nposition startpos\ngo depth 12\nquit\n' | release/NovaZero4_GMStyle/NovaZero4_GMStyle`)
  returned `uciok`, `readyok`, and a `bestmove`; `python-chess` `popen_uci` analysis
  at depth 12 returned `PovScore(Cp(+15), WHITE)` and PV `d2d4`.
- Relative Markdown link check across `README.md`, `CHANGELOG.md`, and
  `docs/novazero/{ARCHITECTURE,TRAINING,BENCHMARKS,RELEASES}.md` — 0 broken links.

Code fixes made during release verification:

- `release/NovaZero4_GMStyle/tools/verify_release.py` no longer special-cases the
  `manifest.json` filename when matching release files; it excludes the manifest from
  the file-set comparison only when the manifest declares
  `manifest_self_hash_excluded: true`. Manifest and `checksums.sha256` were updated to
  the new verifier hash, and `release/stable_release.json` was updated to the new
  manifest SHA-256.
- `tests/test_phase13_stable_promotion.py` was updated so the historical Phase 13
  verifier test no longer overrides the NovaZero3 verifier's own previous-release
  constants, and so the registry assertion reflects the promotion of NovaZero4 while
  still requiring NovaZero3 to be preserved.

## 5. Previous release preservation

- `release/NovaZero3_GMStyle/` was not modified. Manifest SHA-256 remains
  `9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b`; model
  `weights/nnue_hkp_h128.nz13` remains
  `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`.
- Snapshot: `reports/phase15_stable_promotion/previous_release_snapshot/NovaZero3_GMStyle_phase13_snapshot.tar.gz`,
  SHA-256 `2c3fbea9e3684e7a2bf2525ed21b59a1037f9df7ed5dae43f2a57e9cf10f514d`
  (923,602 bytes).
- Frozen hashes: `reports/phase15_stable_promotion/previous_release_hashes.sha256`.
- The release verifier's `previous_release_preserved` check passed.

## 6. README sections completed

`README.md` now covers all requested sections A–O:

A. Project overview and philosophy; B. Current stable release with hashes and status;
C. Technical architecture (16 components verified in source); D. Neural network
architecture with shared-mirror explanation and diagram; E. Training pipeline with E3
configuration; F. Historical development table (Phase 13–15, NovaZero4); G. Benchmark
results with W-D-L, score, Elo CIs, protocol and significance labels; H. Installation
and usage with verified UCI examples and configuration options; I. System requirements
distinguishing tested Linux x86-64 AVX2/FMA from untested platforms; J. Repository
structure (inspected paths only); K. Testing and verification commands and results;
L. Known limitations; M. Development and contribution; N. Licensing and credits based
on `LICENSE_AUDIT.md`; O. Roadmap explicitly marked as future research.

## 7. Additional documentation created or updated

Created:

- `CHANGELOG.md`
- `docs/novazero/ARCHITECTURE.md`
- `docs/novazero/TRAINING.md`
- `docs/novazero/BENCHMARKS.md`
- `docs/novazero/RELEASES.md`
- `docs/novazero/PHASE15_STABLE_PUBLICATION_REPORT.md` (this file)

Updated:

- `README.md`
- `experimental/phase15/tools/verify_phase15.py` (stable promotion checks)
- `.gitattributes` (`*.nz15` tracked by Git LFS)
- `.gitignore` (`artifacts/phase15/features/*.npy` ignored as reproducible cache)

Preserved: `backup/README.md` was not modified.

## 8. GitHub repository and branch

- Repository: `https://github.com/Lilith-VnK/NovaZero-Backup` (private, default branch
  `main`)
- Local branch: `main`
- Remote `main` at inspection: `e6fd84fe750b9c4b07eb22876c03e0fc3647b827`
- Remote `README.md` at that commit is still the placeholder (`# My workspace` /
  `Built with ML AI Code.`).
- New commit is **not yet on the remote**; see §13.

## 9. Commit SHA

- Release commit on local `main`:
  `25748c9b8ac9968b8adfc8b290df5b79682b8da9`
  ("Promote Phase 15 E3 to NovaZero4_GMStyle stable release with docs", parent
  `e6fd84fe750b9c4b07eb22876c03e0fc3647b827`).
- This report and the TRAINING.md config-name correction are committed in a follow-up
  commit whose SHA is reported in the final chat message and is the new local
  `main` HEAD.

## 10. Files included in the commit

Commit `25748c9` contains 212 files (`2,280,726 insertions`, `64 deletions`):

- `release/NovaZero4_GMStyle/` — 11 files (engine, model, launcher, config, manifest,
  checksums, model card, build info, license audit, release README, verifier)
- `release/stable_release.json`, `configs/stable_release.yaml`
- `configs/phase15_*.yaml` — 7 training configs (E1–E7)
- `experimental/phase15/` — 17 files (engine sources/binary, tools)
- `artifacts/phase15/` — 154 files (models, model cards, eval summaries, benchmarks,
  diagnosis, audit, perf, logs, 12 match directories with results and PGNs)
- `reports/phase15_stable_promotion/` — 4 files (snapshot, previous hashes, production
  perf, runtime verification)
- `docs/novazero/` — 10 files (5 new docs, 5 Phase 15 reports)
- `tests/test_phase15.py`, `tests/test_phase15_stable_promotion.py`,
  `tests/test_phase13_stable_promotion.py`
- `README.md`, `CHANGELOG.md`, `.gitattributes`, `.gitignore`

Not committed (intentionally):

- `artifacts/phase15/features/*.npy` — 382 MB reproducible feature cache, ignored by
  the same convention as `artifacts/phase13/features/` and `artifacts/phase14/features/`;
  the small JSON feature metadata files are committed. Copies remain on disk.
- `.mlai/DECISIONS.md` — pre-existing modified workspace decision file, left
  unstaged.
- `artifacts/phase14/verification.json` — regenerated by the Phase 14 verifier run
  above; left unstaged because it records expected post-Phase-15 baseline drift.

## 11. Git LFS upload and verification results

- `.gitattributes` now includes `*.nz15 filter=lfs diff=lfs merge=lfs -text`.
- Local `git lfs ls-files` shows 25 new LFS-tracked files from this work: 8 model
  directories (`p15_e1_*`, `p15_speedtest_1ep`, `phase15_e2`–`e7`) × 3 files
  (`checkpoint_last.pt`, `model.pt`, `nnue.nz15`) plus the release model
  `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15`.
- Staged index pointer for the release model:
  `version https://git-lfs.github.com/spec/v1`,
  `oid sha256:95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`,
  `size 459560`.
- **Remote LFS upload was not performed and remote object availability was not
  verified, because the push was blocked (see §13).** The push command must be rerun
  with approval so the Git LFS pre-push hook uploads these objects; a plain successful
  Git push without LFS upload would not be sufficient and must be verified with
  `git lfs ls-files`/`git lfs status` and remote pointer/object checks afterward.

## 12. Remote README verification

Not verified as published: the remote `main` at `e6fd84fe...` still contains the
placeholder README. The updated `README.md` exists only in local commit `25748c9`
(local SHA-256 of the committed file can be checked with `git show
25748c9:README.md | sha256sum`). Once the push is approved, verify with:

```bash
curl -s -H "Accept: application/vnd.github.raw" \
  https://api.github.com/repos/Lilith-VnK/NovaZero-Backup/contents/README.md | head
```

## 13. Blocked or incomplete operations

- **Blocked:** `git push` to `Lilith-VnK/NovaZero-Backup` `main`. The environment
  refused the push: with autopilot active and the user away, push requires an approval
  that cannot be given automatically. Per the workspace rule this was not retried or
  routed around. Consequently the following remain incomplete:
  - remote `main` does not yet contain commit `25748c9` or the follow-up report commit;
  - Git LFS objects are not uploaded to GitHub's LFS endpoint and remote pointer
    resolution is unverified;
  - remote release files (`release/NovaZero4_GMStyle/`), root README, docs, and
    artifacts are not yet published;
  - the final remote commit SHA, file contents, and LFS object verification required
    for a complete publication are pending.
- **Needs you:** approve/run the push from the workspace with the authorized GitHub
  credential, e.g.:

  ```bash
  url="https://x-access-token:${GITHUB_TOKEN_4}@github.com/Lilith-VnK/NovaZero-Backup.git"
  git push "$url" main
  ```

  Then verify:
  - `git ls-remote https://github.com/Lilith-VnK/NovaZero-Backup.git refs/heads/main`
    matches local `git rev-parse HEAD`;
  - `git lfs ls-files` shows the `.nz15` and `.pt` entries with `*`;
  - GitHub contents API resolves `release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15`
    as an LFS pointer whose oid is `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`;
  - remote `README.md` matches the new documentation.

Other non-blocking notes:

- `python3 experimental/phase14/tools/verify_phase14.py` exits 1 on the current tree
  for the expected historical-baseline drift described in §4.
- No additional GitHub storage or paid capacity was requested or used.

## 14. Rollback instructions

Local (before or after push):

1. To undo the documentation/report follow-up commit only:
   `git revert <report-commit-sha>` (do not rewrite history).
2. To roll the stable registry back to NovaZero3:
   - restore `release/stable_release.json` and `configs/stable_release.yaml` to the
     NovaZero3 entries using
     `reports/phase15_stable_promotion/previous_release_hashes.sha256` and the
     NovaZero3 manifest at `release/NovaZero3_GMStyle/manifest.json` (sha256
     `9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b`);
   - verify with `python3 release/NovaZero3_GMStyle/tools/verify_release.py` and
     `python3 -m pytest -q tests/test_phase13_stable_promotion.py`;
   - keep `release/NovaZero4_GMStyle/` in place as a historical release (do not
     delete it).
3. To revert the release commit entirely on `main` after publication:
   `git revert 25748c9b8ac9968b8adfc8b290df5b79682b8da9` and push normally (no
   force-push); then restore the NovaZero3 registry state as above if rollback of the
   promotion is also intended.
4. `release/NovaZero3_GMStyle/` itself was never modified, so no restore from the
   snapshot tarball is required; if needed, the archived copy is at
   `reports/phase15_stable_promotion/previous_release_snapshot/NovaZero3_GMStyle_phase13_snapshot.tar.gz`
   with verified SHA-256 `2c3fbea9e3684e7a2bf2525ed21b59a1037f9df7ed5dae43f2a57e9cf10f514d`.
