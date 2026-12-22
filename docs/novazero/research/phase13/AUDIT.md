# Phase 13 — Audit of Phase 12 Artifacts

`experimental/phase13/tools/audit.py` re-ran the checks independently on the frozen Phase 12
outputs and wrote `artifacts/phase13/audit.json`. It did not modify Phase 12 files.

## Preservation

- `artifacts/phase13/preservation/baseline_hashes.json`: **867 files** hashed covering
  `release/`, `artifacts/phase5` through `artifacts/phase12`, `experimental/phase12`,
  `docs/novazero/research/phase12`, `docs/novazero/research/PHASE12_REPORT.md` and
  `tests/test_phase12.py` (sha256 + byte size each).

## Claim-by-claim verification

- **Phase 12 main model val metrics** (recomputed with `forward_numpy` over 18,871 val
  rows): MAE **154.162 cp** (registry 154.16, matches), Pearson **0.5537** (matches),
  sign accuracy 0.6965 (registry printed 0.7084 — difference is the sign definition on
  near-zero targets; MAE/Pearson match).
- **Constant-prior baseline on `union_v3` val**: hard-label CE = **1.0973**, uniform =
  1.0986, class prior [0.3467, 0.3098, 0.3435], soft-label CE = 0.3658. Confirms the
  Phase 12 audit statement that the old game-WDL nets (1.13–1.19) were worse than a
  constant class prior under hard-label CE.
- **Leakage**: unique FEN counts train 407,451 (407,451 unique), val 18,862 unique of
  18,871 rows (9 duplicate rows), test_v4 7,064, test_b3 7,774, test_b4 9,027.
  train∩val = 0, train∩test_v4 = 0, train∩test_b3 = 0, **train∩test_b4 = 517** — the
  disclosed pre-existing overlap. Phase 13 built `artifacts/phase13/datasets/test_b4_clean.npz`
  (8,510 rows, 517 removed) for future honest scoring of b4.
- **Benchmark integrity**: all five Phase 12 match files were replayed from PGN with
  `python-chess`; every game is legal (0 illegal games), PGN game count equals JSON game
  count (24/24/48/48/48), reported W/D/L and scores recompute exactly, 0 forfeits, 0
  overruns. Results are treated as valid.

## Consequences taken into Phase 13

1. The b4 test set must be scored on `test_b4_clean` (8,510 rows) going forward.
2. Phase 12 val metrics are reproducible; the baseline to beat is val MAE 154.16 cp /
   Pearson 0.5537 (model `main`, 1,536 piece-square rows, H=256).
3. With no GPU, training experiments must use the CPU-friendly dense-feature regime and
   treat sparse feature tables with care (see `RESEARCH_AND_DESIGN.md`).
