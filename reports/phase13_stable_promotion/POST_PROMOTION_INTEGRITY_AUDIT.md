# NovaZero3_GMStyle — Post-Promotion Integrity Audit

Final status: **INTEGRITY_AUDIT_PASSED_WITH_LIMITATIONS**

Audit date (UTC): 2026-12-21
Audited release: `release/NovaZero3_GMStyle/` (stable, Phase 13 `exp_hyb_h128`)
Expected model SHA-256: `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`

All required verification commands passed on the final code. The status is qualified
only by the preserved historical reports/caches listed under Remaining limitations.

## 1. Manifest inconsistency: root cause and current state

### Reported failure

The earlier execution reported `files_and_manifest` failing because
`tools/verify_release.py` had been modified after its hash was recorded in
`manifest.json`.

### Exact inconsistency found

- `release/NovaZero3_GMStyle/tools/verify_release.py` (24,027 bytes at that time) was
  edited at `2026-12-20 18:52:48 UTC` after an earlier manifest had hashed a previous
  copy of that file.
- The manifest was regenerated at `2026-12-20 18:53:02 UTC` (after the last edit to
  `verify_release.py`) and the verification block was refreshed, so at audit start
  the on-disk hashes already matched. Every manifest entry was re-checked against the
  actual release directory, not just `verify_release.py`:
  - 8 entries in `manifest["release_files"]`: 8 matched size + SHA-256, 0 mismatched.
  - 9 files on disk: the 8 listed files plus `manifest.json` itself.
  - 0 missing files, 0 unlisted files.
- Two metadata/schema defects remained despite the matching hashes:
  1. `manifest.json` excluded itself from `release_files` (to avoid a circular hash),
     but that exclusion was not documented anywhere in the manifest or release docs.
  2. `manifest["verified_utc"]` was `2026-12-20T18:52:51Z`, while the report it cites,
     `reports/phase13_stable_promotion/runtime_verification.json`, has
     `created_utc: 2026-12-20T18:56:42Z`; the manifest had captured the earlier run's
     timestamp even though the embedded verification results matched the final report.
- `reports/phase13_stable_promotion/FINAL_REPORT.md` embeds an abbreviated manifest
  and the promotion-time file hash table. It is a historical report and was left
  unchanged. Its recorded per-file hashes refer to the pre-audit files (see below).

### Manifest repair performed

- Added explicit self-hash documentation to `manifest.json`:
  - `"manifest_self_hash_excluded": true`
  - `"manifest_self_hash_note"`: states that `manifest.json` is excluded from
    `release_files` to avoid a circular self-hash, and that its SHA-256 is recorded in
    `release/stable_release.json` (`manifest_sha256`) and in each verification report
    (`files_and_manifest.manifest_sha256`).
- Made `tools/verify_release.py::check_files_and_manifest` require both:
  - `manifest["manifest_self_hash_excluded"] is True`
  - `"manifest.json" not in manifest["release_files"]`
- Updated `README.md` to document the self-exclusion and point the verification
  report command at `post_promotion_verification.json` (not the historical
  `runtime_verification.json`).
- Recomputed all 8 `release_files` entries from the final files and aligned
  `verified_utc` with the cited final promotion report (`2026-12-20T18:56:42Z`).
- Updated `release/stable_release.json`: `manifest_sha256` and `updated_utc`
  (`2026-12-21T01:01:52Z`).
- Self-referential hashing: `manifest.json` is still not listed inside itself; its
  SHA-256 is pinned outside the manifest in `release/stable_release.json` and in the
  verification reports. No circular dependency exists.

### Hash changes (before -> after)

| File | Before SHA-256 (bytes) | After SHA-256 (bytes) |
|---|---|---|
| `README.md` | `44e61d3cb6b91cf8e47e9262831bd599ce8f46ba1932aefd4dbcd06c6e33e9c5` (2108) | `b0cc56e644b7759e8ccf356a0931b448401ea9e15187d70ffd7d13eafd22faec` (2358) |
| `tools/verify_release.py` | `b15a1a65a47242e16d4b46982f079c10a708503086d71913ba294dc071fcf979` (24027) | `cb44c44886cf9cda7327157ad8228e94888ec378de21e57185bcc25995f03dd9` (24880) |
| `manifest.json` (self hash) | `367523a993ada5c1907681f5ef2c3f250ce8ad73d6da6e95f0da0a3ffc6252fa` | `9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b` |

Unchanged release payload hashes (re-verified):
- `weights/nnue_hkp_h128.nz13`: `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`
- `engine/nz13`: `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962`
- `NovaZero3_GMStyle`: `63216e03474f7eeca5a3f3b590c9ee7592d7d096d23787347322d03acf8ad4be`
- `LICENSE_AUDIT.md`, `MODEL_CARD.md`, `config/runtime.json`: unchanged and matching.

Independent post-repair pass (separate from `verify_release.py`) confirmed 8/8
entries match size + SHA-256, 0 missing, 0 unlisted, self-exclusion declared,
manifest hash matches `release/stable_release.json` and
`reports/phase13_stable_promotion/post_promotion_verification.json`.

## 2. Files modified and reasons

1. `release/NovaZero3_GMStyle/tools/verify_release.py` — added `-O` guard, self-hash
   exclusion assertions, and explanatory comment on the aggregation exception.
2. `release/NovaZero3_GMStyle/README.md` — documented manifest self-exclusion and
   pointed the verify command at the new post-promotion report.
3. `release/NovaZero3_GMStyle/manifest.json` — self-exclusion fields, recomputed
   hashes for the two edited release files, aligned `verified_utc`.
4. `release/stable_release.json` — updated `manifest_sha256` and `updated_utc`.
5. `novazero/release.py` — added `is_generated_python_cache()`; `verify_release()`
   now excludes only `__pycache__/*.pyc|pyo` from the file-set comparison, reports
   them in `ignored_generated_cache_files`, and sets `PYTHONDONTWRITEBYTECODE=1` on
   the UCI subprocess.
6. `novazero/phase5_release.py` — same cache classification and subprocess env for
   the NovaZero2 historical verifier (shares the helper from `novazero.release`).
7. `experimental/phase14/tools/build_preservation_manifest.py` — added
   `novazero/release.py` and `novazero/phase5_release.py` to the authorized
   `EXCLUDE` list for this audit's source-only fix.
8. `artifacts/phase14/preservation/prior_phase_tree_hashes.json` — regenerated with
   the project builder (n=46479; `baseline_excluded_paths` now includes those two
   files plus the previously excluded roadmap doc).
9. `experimental/phase14/tools/verify_phase14.py` — added hash-pinned
   `AUDIT_AUTHORIZED_BASELINE_UPDATES` for the two edited source files; any other
   baseline mismatch still fails, and a different hash of those two files also fails.
10. `artifacts/phase14/verification.json` — rewritten by running the Phase 14
    verifier (generated verification output).
11. `tests/test_phase13_stable_promotion.py` — added 6 regression tests (see below).
12. `reports/phase13_stable_promotion/post_promotion_verification.json` — new
    verification report for the repaired manifest.
13. `reports/phase13_stable_promotion/POST_PROMOTION_INTEGRITY_AUDIT.md` — this report.

A temporary `release/NovaZero3_GMStyle/tools/__pycache__` created while developing
the regression test was removed; the final release tree contains exactly 9 files.

## 3. Exception-handling audit (`tools/verify_release.py:557`)

Original line: `except Exception as exc:  # noqa: BLE001` inside `main()`'s
per-check loop.

Decision: **keep the broad catch**, with an explanatory comment.

Control-flow evidence:
- Each named check is called inside `try`; the `except` records
  `{"ok": False, "error": "<ExceptionType>: <message>"}` and never sets `ok=True`.
- `ok = all(c["ok"] for c in checks)`; `status` is `PROMOTION_SUCCESS` only when
  `ok` is true, otherwise `PROMOTION_FAILED`, and `main()` returns `1` for any
  failed check (report writing occurs after, and is outside the `try`).
- It therefore does not suppress integrity failures or convert exceptions into
  successful checks; it preserves error type and message in the report and keeps
  aggregating remaining checks. `KeyboardInterrupt`/`SystemExit` are not caught.
- Real weakness found and fixed: validation uses 102 `assert` statements, which
  Python strips under `python -O`, potentially turning failures into silent passes
  without raising into the `except`. Added a module-level guard
  (`if not __debug__: raise SystemExit(...)`) so `python -O verify_release.py`
  exits nonzero with a clear message instead of passing.

Regression tests added to `tests/test_phase13_stable_promotion.py` (all pass):
- `test_release_verifier_rejects_corrupted_hash` — same-size byte flip in copied
  `README.md` raises `sha256 mismatch for README.md`.
- `test_release_verifier_rejects_missing_file` — deleting copied
  `LICENSE_AUDIT.md` raises `listed release file missing: LICENSE_AUDIT.md`.
- `test_release_verifier_rejects_unlisted_file` — extra file raises
  `unlisted release files`.
- `test_release_verifier_failed_check_exits_nonzero` — corrupted copy run through
  `main()` returns `1`, report shows `PROMOTION_FAILED` and the preserved error.
- `test_release_verifier_refuses_optimized_mode` — `python -O` invocation exits
  nonzero with the `without python -O` message.
- `test_historical_verifiers_ignore_only_generated_python_cache` — only
  `__pycache__/*.pyc|pyo` is classified as generated; `.py`, non-bytecode cache
  files, and `.pyc` outside `__pycache__` are not ignored.

## 4. Historical test failure diagnosis

Baseline before any edit: `python3 -m pytest -q` -> **179 passed, 2 failed**:
- `tests/test_phase4_release.py::test_release_manifest_and_uci`
- `tests/test_phase5.py::test_phase5_release_manifest_and_uci`

Exact root cause:
- Running the historical release UCI launchers imports `release/NovaZero1_GMStyle/novazero/...`
  and `release/NovaZero2_GMStyle/novazero/...`, which creates Python bytecode
  caches under `novazero/__pycache__/` inside those release directories (16 `.pyc`
  files currently present; not tracked in git and not listed in their manifests).
- `novazero/release.py::verify_release` and `novazero/phase5_release.py::verify`
  computed `actual` as every file under the release directory except
  `manifest.json`, then `extra = actual - listed`; the generated `.pyc` files
  therefore appeared in `unlisted_files`, making `manifest_all_hashes_ok` false.
  Manifest hash checks and UCI checks were otherwise valid.
- The tests were not "wrong" about extra files; the verifiers failed to distinguish
  generated Python runtime artifacts from tracked release assets.

Safest fix applied:
- Kept historical release directories byte-for-byte untouched (`release/NovaZero1_GMStyle/`
  and `release/NovaZero2_GMStyle/`; the 16 pre-existing `.pyc` files remain).
- In both historical verifiers, ignored only paths with a `__pycache__` component
  ending in `.pyc`/`.pyo`, reported them under `ignored_generated_cache_files`, and
  still reject any other unlisted file and still verify every manifest hash and the
  UCI handshake/legal move.
- Set `PYTHONDONTWRITEBYTECODE=1` on the launched UCI subprocess so verification no
  longer writes new caches into historical release directories.
- Both previously failing tests now pass, and the classification regression test
  pins that only generated bytecode caches are excluded.

## 5. Verification results (commands, exit codes, results)

Baseline at audit start:
- `python3 -m pytest -q` -> 179 passed, 2 failed (the two tests above), exit 1.
- `python3 release/NovaZero3_GMStyle/tools/verify_release.py` -> `all_ok: true`,
  `PROMOTION_SUCCESS`, exit 0 (manifest hashes already matched at audit start).

Final code:
| Check | Command | Exit | Result |
|---|---|---:|---|
| Stable release verifier + new report | `python3 release/NovaZero3_GMStyle/tools/verify_release.py --report reports/phase13_stable_promotion/post_promotion_verification.json` | 0 | `all_ok: true`, `PROMOTION_SUCCESS`, 9/9 checks true; `files_and_manifest.manifest_sha256 = 9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b` |
| UCI handshake | `printf 'uci\nisready\nquit\n' \| timeout 20 release/NovaZero3_GMStyle/NovaZero3_GMStyle` | 0 | `id name NovaZero3_GMStyle`, `StableModel exp_hyb_h128`, `ModelSHA256 bdcf16...`, `uciok`, `readyok` |
| Model SHA-256 | `sha256sum release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13` | 0 | `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`; header `NZ13HKP1` v1 |
| Phase 13 completion | `python3 experimental/phase13/tools/verify_completion.py` | 0 | `all_ok: true` (`baseline 867`, `matches 9`, `anchors 3`, `maia_games 300`) |
| Phase 14 preservation | `python3 experimental/phase14/tools/verify_phase14.py` | 0 | `all_ok: true`; baseline_checked 46479, mismatches 0; prior_phase_tree 46479, mismatches 0, unlisted 0; pinned 27/27; `phase14_artifacts_ok: true`; authorized updates: `novazero/phase5_release.py`, `novazero/release.py` |
| Relevant tests | `python3 -m pytest tests/test_phase13_stable_promotion.py tests/test_phase13.py tests/test_phase13_completion.py tests/test_phase14.py tests/test_phase4_release.py tests/test_phase5.py -q` | 0 | 66 passed |
| Full suite | `python3 -m pytest -q` | 0 | 187 passed in 69.31s |

## 6. Preservation evidence

- `release/NovaZero2_GMStyle/`: 24 baseline-hashed files checked, 0 mismatches,
  0 missing; directory not modified (the 16 total generated `.pyc` files across
  NovaZero1/NovaZero2 are pre-existing runtime caches, left in place).
- `release/NovaZero1_GMStyle/`: 37 baseline-hashed files checked, 0 mismatches.
- `artifacts/phase13/`: 6,517 baseline-hashed files checked, 0 mismatches;
  `artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13` still hashes to
  `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`.
- Phase 14 experimental checkpoints/datasets/benchmark: `verify_phase14.py`
  `phase14_artifacts` reports all verified hashes OK, including
  `artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14`
  (`137d02c6...`) and all `models_clean/` and `models/` checkpoints; none modified.
- Historical reports unchanged:
  - `runtime_verification.json` SHA-256 `62a8075065c98e611ce3dd5d6598ec187b5364844b6c228c53e6ab6f72af5384`, mtime 2026-12-20T18:56:42Z.
  - `FINAL_REPORT.md` SHA-256 `bafa263f12d3e39e5ab3fde71ff0551694110f07bac5c715dc8193295ff808ac`, mtime 2026-12-20T18:56:30Z.
  - `previous_release_manifest.json` and `previous_release_hashes.sha256` untouched.
- Phase 14 prior-tree manifest regenerated with n=46479 and explicit exclusions;
  preservation independent check `ok: true`.

## 7. Remaining limitations

- Historical reports were preserved unchanged as required, so
  `runtime_verification.json` still records the promotion-time
  `manifest_sha256 = 367523a9...` and `FINAL_REPORT.md` lists pre-audit hashes for
  `README.md`/`tools/verify_release.py`. Current authoritative hashes are in
  `manifest.json`, `release/stable_release.json`, `post_promotion_verification.json`,
  and this audit report.
- The 16 pre-existing generated `.pyc` files under the two historical release
  directories were not deleted (strict no-modify requirement); verifiers now ignore
  only such generated caches and reject any other extra file.
- `novazero/release.py` and `novazero/phase5_release.py` are the only baseline source
  files changed; Phase 14 preservation verification explicitly allowlists their exact
  new SHA-256 values and fails on any other baseline change.
- The Phase 14 E1 vs E2 head-to-head benchmark was intentionally not started, as
  required; `exp_hyb_h128` remains the official stable model.
