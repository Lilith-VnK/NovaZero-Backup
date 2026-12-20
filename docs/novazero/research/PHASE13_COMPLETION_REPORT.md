# NovaZero Phase 13 Completion Report

Status: **complete** for the five previously unfinished Phase 13 items and the
methodology, independent validation, weakness analysis and Phase 14 readiness stages.

**Decision: `promote_recommended` for `exp_hyb_h128`.**
The official release `release/NovaZero2_GMStyle/` remains untouched; production
promotion is NOT executed and requires explicit user authorization. The Grandmaster
strength gate is **not met** (near parity with Stockfish `UCI_Elo 2000` at 100 ms).

Primary evidence: `artifacts/phase13/completion/verification.json` (`all_ok: true`),
`results_summary.json`, `experiment_registry.json`, `promotion_decision.json`.

## 1. Executive summary

- Matched dense experiment completed: with identical expanded 734,709-row data, 12
  epochs, corrected protocol and current engine (96 games, 48 openings x2 colors),
  `exp_hyb_h128` beats `exp_kb1_h256_e12` at every tested budget:
  6000 nodes +137.4 Elo (CI 68.6..209.9), 12000 nodes +118.0 Elo (CI 50.6..188.5),
  100 ms +210.5 Elo (CI 135.8..291.6). 0 forfeits, 0 illegal moves, 0 overruns.
- Method defect fixed: `match_v2.py` (`phase13_corrected_v1`) sends full move history,
  verifies options, tracks two-sided forfeits/illegal/overruns, records transcripts
  and binary/option/hardware metadata, and uses likelihood-based Elo CIs.
- Independent anchors (Stockfish 19, `UCI_LimitStrength`, Threads=1, Hash=16, 100 ms,
  200 games per anchor, 100 openings x2 colors, 0 anomalies):
  - vs UCI_Elo 1320: 193-4-3, score 0.9750, +579.7 Elo (CI 462.3..728.2)
  - vs UCI_Elo 1600: 154-24-22, score 0.8300, +235.1 Elo (CI 180.4..293.3)
  - vs UCI_Elo 2000: 94-41-65, score 0.5725, +42.0 Elo (CI -2.0..86.5)
- Frozen Maia progress benchmark, isolated `phase13_candidate` series, 100 games per
  level at 100 ms, pure-policy lc0 Maia (lc0 binary hash recorded, weights verified):
  - Maia 1100: 98-2-0, 99.0%
  - Maia 1300: 96-4-0, 98.0%
  - Maia 1500: 89-10-1, 94.0%
- Weakness analysis: 500-position paired endgame analysis, 500-position expanded
  tactical suite with category breakdown, model resource/search-quality comparison,
  fixed-node determinism, tactical stability, time management, policy head metrics.
- Targeted experiments:
  - Endgame-weighted retrain `exp_hyb_h128_ew3`: small validation gain (val MAE
    139.48 vs 139.94; endgame paired mean 45.43 vs 48.51 cp) but worse test sets
    (test_v4 158.01, test_b4_clean 133.66) and match loss 31-19-46 (-45.6 Elo,
    CI -110.3..+18.1) vs `exp_hyb_h128`; rejected.
  - Policy move ordering (all legal moves retained): 42-19-35, +21.2 Elo
    (CI -42.4..+85.2), statistically neutral.
  - Policy top-k root restriction: k=4 0-0-96; k=8 -409.4; k=16 -147.2; k=32 -8.5.
    Diagnosed as genuine restriction harm (monotonic in k), not a wrapper failure;
    wrapper `searchmoves` bug (not stripping pre-existing token) fixed and tested.
- Full pytest: 161 passed; phase tests 22 passed; compileall passes; all 12 completion
  match PGNs and 300 Maia PGNs replay legally; model/checkpoint/dataset hashes and
  867 Phase 5-12 baseline files verify.

## 2. Stage A — Matched dense architecture experiment

`configs/phase13_expanded_kb1_h256.yaml` vs `configs/phase13_expanded_hyb_h128.yaml`
were completed with matched data/epochs and evaluated under
`phase13_corrected_v1` (96 games each, seed 13, openings `phase13_100` subset 48 x2
colors, workers 8, 16 vCPU):

| Match (candidate = exp_hyb_h128 vs exp_kb1_h256_e12) | W-D-L | Score | Elo | CI95 |
|---|---|---:|---:|---|
| 6000 nodes | 62-13-21 | 0.7135 | +137.4 | 68.6..209.9 |
| 12000 nodes | 59-14-23 | 0.6875 | +118.0 | 50.6..188.5 |
| 100 ms | 71-13-12 | 0.8073 | +210.5 | 135.8..291.6 |

Model quality (same expanded dataset, `evals_*.json` / model cards):
exp_hyb_h128 best epoch 10, val MAE 139.94, Pearson 0.6627, test_v4 154.51,
test_b3 124.16, test_b4 126.79, test_b4_clean 130.24; exp_kb1_h256_e12 best epoch 3,
val MAE 147.95, Pearson 0.6216, test_v4 167.76, test_b3 129.01, test_b4 130.83,
test_b4_clean 133.86.
Hybrid also has ~30% higher search NPS (1.152M vs 0.884M at 6000 nodes).

The earlier 48-game Phase 13 ablation (`abl_hyb_vs_kb1exp_nodes6000.json`) showed
-14.5 Elo under the old protocol; the matched 96-game corrected experiments reverse
that result decisively across all three budgets.

## 3. Stage B — Corrected benchmark protocol

Implemented and documented in `docs/novazero/research/phase13_completion/CORRECTED_RUNNER.md`.
Validation via `tests/test_phase13_completion.py` (12 tests) and full PGN/JSON
re-verification of every stored completion match in `verify_completion.py`.
Historical Phase 12/13 old-protocol results remain flagged as `phase12_match_v1`,
not mixed with `phase13_corrected_v1` results.

## 4. Stage C — Independent Stockfish anchors

200 games per anchor, 100 openings x2 colors, 100 ms/move, seed 13; candidate
`exp_hyb_h128`, default options; opponent `/tools/stockfish/stockfish/stockfish-linux-x86-64-universal`
(Stockfish 19, SHA-256 `0f83d24c...`), `UCI_LimitStrength=true`, `UCI_Elo`,
Threads=1, Hash=16. Current engine binary `81bd03d6...`, 0 anomalies.

| Anchor | W-D-L | Score | Elo | CI95 |
|---|---|---:|---:|---|
| SF UCI_Elo 1320 | 193-4-3 | 0.9750 | +579.7 | 462.3..728.2 |
| SF UCI_Elo 1600 | 154-24-22 | 0.8300 | +235.1 | 180.4..293.3 |
| SF UCI_Elo 2000 | 94-41-65 | 0.5725 | +42.0 | -2.0..86.5 |

The candidate is far below Grandmaster strength; it is roughly at the 2000-Elo anchor
with wide uncertainty at the next level. Details:
`docs/novazero/research/phase13_completion/INDEPENDENT_ANCHORS.md`.

## 5. Stage D — Frozen Maia benchmark

Protocol frozen revision A (`benchmarks/maia/MAIA_BENCHMARK_PROTOCOL.md`), config
`configs/maia_bench.yaml` extended with isolated `phase13_candidate` series pointing
to `exp_hyb_h128` export (`bdcf16b4...`); weights verified against
`benchmarks/maia/weights/SHA256SUMS`; lc0 pure-policy `go nodes 1`; 100 games per
level, 100 ms NovaZero, seed 20261218; current binary; 0 forfeits/illegal moves.

| Maia level | W-D-L | Score | White / Black |
|---|---:|---:|---|
| 1100 | 98-2-0 | 99.0% | 99.0% / 99.0% |
| 1300 | 96-4-0 | 98.0% | 98.0% / 98.0% |
| 1500 | 89-10-1 | 94.0% | 96.0% / 92.0% |

Maia reporting bug fixed: per-color percentage used factor 200 instead of 100 in
`benchmarks/maia/maia_bench.py` and `maia_report.py`; regenerated summaries from CSV.
Historical Phase 1/5/7 Maia series were never loaded into `benchmarks/maia/results`;
only the new isolated Phase 13 candidate series was run here.

## 6. Stage E — Weaknesses, endgame, tactical, policy

See `docs/novazero/research/phase13_completion/TACTICAL_ENDGAME_POLICY.md`.

- Paired endgame analysis (500 FENs, SF depth 12, 6000 nodes, 10k bootstrap):
  exp_hyb_h128 mean cp loss 48.51 (median 8.0, hit 75%, blunder 6.6%) vs dense
  exp_kb1_h256_e12 72.70 (8.0, 76.6%, 8.0%); paired mean diff -24.19 cp
  CI -65.79..+0.43. vs hyb_h128 -3.35 cp CI -11.42..+4.92.
- Expanded tactical suite (500 positions, 6 categories): exp_hyb_h128 mean 168.15
  (hit 57.2%, blunder 15.2%) vs dense 139.75 (55.4%, 16.8%); weakest categories
  defense (mean 299.6) and tactical_endgame (237.5).
- Endgame-weighted training (`exp_hyb_h128_ew3`, config
  `configs/phase13_completion_hyb_h128_ew3.yaml`, 3x endgame weight): rejected after
  match 31-19-46 (-45.6 Elo, CI -110.3..+18.1).
- Policy head (`policy_results.json`, trained on 18,917 val / 18,821 test human rows):
  val top-1 20.36%, top-5 51.73%; unseen-expanded-train test top-1 28.21%, top-5
  61.99%; objective quality on 200 positions: policy top-1 mean 230.1 cp / 25%
  blunders vs eval-only 50.6 cp / 5.5% vs human 37.0 cp / 3.0%.
- Policy search k-scaling proves k=4 loss is restriction-driven; ordering neutral.
- Search quality (`search_quality.json`): fixed-node determinism 20/20 identical;
  100 ms wall mean 94.58 ms, 0/40 over 150 ms; 6000 nodes mean depth 5.025,
  1.787M NPS; TT size/behavior and tactical stability recorded in JSON.

## 7. Stage F — Research synthesis and Phase 14 direction

See `docs/novazero/research/phase13_completion/PHASE14_ROADMAP.md`. Key conclusions:
keep hybrid king-relative NNUE (`exp_hyb_h128`); reject dense kb1_h256, endgame
weighting and policy top-k search gating; prioritize tactical/defensive data and
search (defense/tactical_endgame weakest), NNUE scale-up with matched evaluation,
search efficiency, stronger external anchors, then a separate Grandmaster-style layer
evaluated independently from strength.

## 8. Stage G — Engineering, build, performance, reproducibility

See `docs/novazero/research/phase13_completion/ENGINEERING_REPRODUCIBILITY.md`.
- Clean reproducible build of `experimental/phase13/engine/nz13`
  (`make -C experimental/phase13/engine`, `-march=native`): byte-identical SHA-256
  `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962` verified by
  separate-path rebuild.
- `PORTABLE=1` supported for portable builds; default native build used for all
  benchmarks; identity `NovaZero13-Experimental`; `searchmoves` root filtering added.
- Engine/architecture/performance/determinism/UCI tests in `tests/test_phase13.py`,
  `tests/test_phase13_completion.py`, `tests/test_native.py`.
- Native library `native/libnovazero.so` untouched this stage; Phase 5 release
  untouched.

## 9. Stage H — Verification checklist (1-20)

| # | Check | Result |
|---:|---|---|
| 1 | Clean native engine build | pass (reproducible hash `81bd03d6...`) |
| 2 | Build logs/flags | recorded in `transcripts/build.log` |
| 3 | Engine identity | `NovaZero13-Experimental` |
| 4 | Eval latency | exp_hyb_h128 0.0934 ms/pos |
| 5 | Search latency/depth/NPS | 6000 nodes depth 5.133, 1.152M NPS; 100 ms wall 94.58 ms |
| 6 | Fixed-node determinism | 20/20 identical move/depth/score |
| 7 | Deterministic rebuild | byte-identical binary |
| 8 | Perft | tests/test_phase13.py perft pass |
| 9 | Python/native parity | tests pass |
| 10 | Incremental vs fresh | tests pass |
| 11 | Invalid-FEN handling | test passes |
| 12 | UCI handshake/options/history | tests pass |
| 13 | Repetition regression | test passes |
| 14 | Leakage audit | expanded train vs eval sets 0; test_b4_clean 0 overlap |
| 15 | Checkpoint hashes | `verification.json` model export/checkpoint hashes match cards |
| 16 | Dataset hashes | expanded `2bac6c6e...` matches manifest; clean `86c67550...` matches audit |
| 17 | Historical preservation hashes | 867/867 baseline files match |
| 18 | PGN legality | all 12 completion PGNs + Maia PGN replay legally |
| 19 | Game-count verification | all counts recompute exactly |
| 20 | Forfeit/overrun verification | 0 forfeits, 0 illegal moves, 0 overruns |

- Full pytest: 161 passed in 53.54s (`transcripts/pytest_full.log`).
- Phase tests: 22 passed in 17.66s (`transcripts/pytest_phase13.log`).
- Compileall: exit 0 in 0.16s after final source edit (`transcripts/compileall.log`).
- `verify_completion.py`: `all_ok: true` (`verification.json`).

## 10. Limitations and open items

- No candidate is Grandmaster strength; evals show the value model still loses ~40-50
  cp mean in defensive/endgame positions vs human moves.
- Engine binary rebuilt for `searchmoves`/identity after the original dense matches
  and anchors (`b192fede...` -> `81bd03d6...`); old binary `b192fede...` was not
  archived, though its hash and all PGN/JSON results are preserved and verified.
- Historical Phase 1/5/7 Maia series have no stored results; only the new Phase 13
  candidate series was executed in this completion.
- Endgame policy/label experiments beyond sample weighting (e.g. stronger value
  distillation, deeper SF labels) remain Phase 14 work.
- Promotion of `exp_hyb_h128` to `release/NovaZero2_GMStyle/` is intentionally not
  performed without explicit user authorization.
