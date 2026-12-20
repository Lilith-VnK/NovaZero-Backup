# Phase 4 — Strength and identity validation, release `NovaZero1_GMStyle`

Measured on this workspace: 4 CPU cores, no GPU, 2026-12-17. Raw numbers are in
`artifacts/phase4/`: `human_eval.json`, `sealed_open.json`, `sealed_results.json`,
`gauntlet.json`, `gauntlet.pgn`, `release_verify.json`, `sealed/sealed_manifest.json`.
Release package: `release/NovaZero1_GMStyle/`.

## 1. External gauntlet (Stockfish 19, fixed 50 ms/move)

Config: `configs/phase4_gauntlet.yaml`, run against the release executable
`release/NovaZero1_GMStyle/NovaZero1_GMStyle`. Twelve book openings from the standard
repertoire were played colour-swapped (each opening once with NovaZero White, once with
Black) with 25/50/25 trinomial SPRT (elo0 −50, elo1 +50, alpha = beta = 0.05, bounds
−2.944..+2.944) and 120-ply draw cap. Stockfish 19 (GPL-3.0) was run as an external UCI
process, single-threaded, 16 MB hash.

| Opponent | Games | W/D/L | Score | Elo est. ± 95% CI | LLR | SPRT |
|---|---|---|---|---|---|---|
| Stockfish 19 `UCI_LimitStrength` Elo 1320 | 12 | 0/0/12 | 0.000 | −2400.0 (score-floor clamp, CI undefined) | −3.454 | accept_h0 |
| Stockfish 19 Skill Level 0 | 12 | 0/3/9 | 0.125 | −338.0 ± 194.6 | −3.473 | accept_h0 |

Integrity checks on the final release binary: 0 illegal moves, 0 forfeits/time losses,
0 startup errors; 587 NovaZero moves with 0 timing overruns (> 1.5 × budget + 20 ms),
mean move time 29.0 ms vs Elo 1320 and 28.7 ms vs Skill 0, max 64.8 / 63.4 ms at the
50 ms movetime. 21 games ended by checkmate and 3 by threefold repetition; PGN is
`artifacts/phase4/gauntlet.pgn`. These numbers come from the rerun after the native
library rebuild (`libnovazero.so` rebuilt from the current `native/search.hpp`).

Interpretation: SPRT accepted H0 (Elo difference ≤ −50) against both low-level Stockfish
settings after 12 games per opponent (the SPRT lower bound was reached). `NovaZero1_GMStyle`
is weaker than low-level Stockfish at this time control — the smoke-scale NNUE weights
(20k training rows on CPU) do not provide competitive strength, and the style layer does
not change that. The strength result is reported as measured (an exploratory 12-game run
before the final native-library rebuild scored 0/2/10 and 0/0/12, also accepting H0; the
final artifact above is the release-binary run). Lc0 was not run: the latest GitHub
release has no Linux x86-64 binary and its network weights are hosted outside the
allowlisted hosts; the gauntlet therefore covers Stockfish levels only.

## 2. Human-likeness evaluation

Implementation: `novazero/human_eval.py`; config `configs/phase4_human_eval.yaml`.
Phases are derived from the position-type label: opening = type 0, middlegame = quiet +
tactical middlegame types, endgame = quiet + tactical endgame types. Agreement is measured
against real GM moves on held-out positions; objective-policy baseline is the NNUE policy
head; uniform baseline is uniform over legal moves. The hybrid self-harm check compares
the chosen move (search depth 3) against an independent deeper verifier (depth 4), with
margin 40 cp and self-harm threshold 150 cp, versus the objective-search best move.

### Public held-out split (Phase 3 Lichess 2024-01 test split, seed 2026)

- Style-head GM agreement: top-1 **0.1990**, top-3 **0.4037**, CE 2.839 (n = 3000);
  objective policy top-1 0.1553; uniform top-1 0.0542.
- By phase (style top-1 / objective top-1): opening 0.351 / 0.233, middlegame 0.126 /
  0.118, endgame 0.188 / 0.151.
- Type head: accuracy 0.699, macro-F1 0.580.
- No self-harm (120 positions): margin-violation rate **0.0**, self-harm rate (>150 cp)
  **0.0**, hybrid mean loss 1.73 cp (max 23) vs objective baseline 8.42 cp (objective
  margin-violation rate 0.033); fallback rate 2.5%; style top-3 rate 0.275, style
  deviation rate 0.942; GM hit-at-1 0.083.

### Sealed test set (opened once, pre-registered)

- Source: Lichess 2024-02 shard `train-00000-of-00388.parquet` (CC0-1.0), SHA-256
  `7b272ea2…e21c3`; 160 games / 4,000 positions, SHA-256
  `e158c866f3956879df9ca7cc5df7d80b4abe7692a558ea11b8d1998521efda6f`.
- Pre-registration: `docs/novazero/research/PHASE4_PREREGISTRATION.md` (SHA-256
  `9773136c…df7e`) and `configs/phase4_prereg.yaml`, frozen before opening.
- One-shot open: `python -m novazero.sealed open --config configs/phase4_prereg.yaml`
  verified both hashes, created `artifacts/phase4/sealed_open.json`, ran the evaluation
  (seed 2029), and wrote `artifacts/phase4/sealed_results.json`. A second open is refused
  (tested both in the real run and in `tests/test_phase4_release.py`).
- Result: **16 / 16 pre-registered thresholds passed**.

| Metric | Result | Threshold |
|---|---|---|
| Style GM top-1 (n=3000) | 0.1990 | ≥ 0.150 |
| Style GM top-3 | 0.4017 | ≥ 0.320 |
| Style top-1 / uniform top-1 | 3.52 | ≥ 2.5 |
| Style top-3 / uniform top-3 | 2.66 | ≥ 2.0 |
| Style top-1 − objective-policy top-1 | +0.0497 | ≥ 0.000 |
| Style top-1 opening / middlegame / endgame | 0.3532 / 0.1245 / 0.2143 | 0.250 / 0.080 / 0.100 |
| Type-head accuracy / macro-F1 | 0.7137 / 0.6211 | 0.600 / 0.450 |
| Hybrid margin-violation rate (120 positions) | 0.000 | ≤ 0.020 |
| Hybrid self-harm rate (>150 cp) | 0.000 | ≤ 0.020 |
| Hybrid − objective mean loss (cp) | −5.46 | ≤ 0.000 |
| Hybrid GM hit-at-1 | 0.0833 | ≥ 0.040 |
| Hybrid style top-3 rate / deviation rate | 0.2667 / 0.9333 | 0.150 / 0.500 |

Sealed objective-policy top-1 was 0.1493 and uniform top-1 0.0566. Hybrid mean objective
loss was 1.88 cp (max 30 cp) versus 7.34 cp for the objective search best move; objective
baseline margin-violation rate was 0.0083. Caveats: the sealed hybrid sample has only 3
endgame positions after the random draw, so the by-phase hybrid style consistency numbers
for endgame (style top-3 0/3) are not reliable; phase-level style-head agreement uses the
full agreement sample (opening n=807, middlegame n=1759, endgame n=434).

Reproducibility note: the sealed set was opened once with the code state at pre-registration
(fixed-depth searches reused the transposition table across calls). A later fix made
untimed fixed-depth searches use a fresh table (restoring Phase 3 test determinism and
removing a small score discrepancy in verification). In line with the one-shot rule the
sealed set was not reopened after that fix; the public split was re-run on the final code
(numbers above) and the timed UCI path used by the release/gauntlet is unaffected by the
untimed-table change.

## 3. Model cards, checkpoint hashes, license audit, reproducibility manifest

Generated by `python -m novazero.release --config configs/phase4_release.yaml --verify`:
- `MODEL_CARD.md` / `MODEL_CARD.json`: architecture, training data, metric definitions,
  baselines, public + sealed + gauntlet results, intended use, out-of-scope uses,
  limitations, ethics, checkpoint hashes.
- `manifest.json`: SHA-256 of every release file, source checkpoint hashes, git commit
  (`06c3fba`, working tree contains the uncommitted NovaZero implementation), environment
  (Python 3.11.2, numpy 2.4.6, CPU-only), data source URLs/hashes, reproduction commands,
  and the full-scale GPU note.
- `LICENSES.md` / `license_audit.json`: Lichess dataset CC0-1.0 cleared; **ChessFENS
  (Phase 1/2 NNUE training data) has no declared license — risk flagged**, weights should
  be retrained on a CC0 source before public redistribution; Stockfish 19 (GPL-3.0) and
  python-chess (GPL-3.0+) are external evaluation/tooling only and not bundled; project
  code has no repository LICENSE file (action needed before public redistribution);
  numpy/torch/pyyaml/pyarrow/datasets are tooling/runtime dependencies not bundled.
- `README.md`: UCI interface documentation, options, time management, files, limitations.

## 4. Release `NovaZero1_GMStyle`

Path: `release/NovaZero1_GMStyle/` (35 files + manifest). Includes the launcher
`NovaZero1_GMStyle`, runtime package (`novazero/uci.py`, `hybrid.py`, `style.py`,
`native.py`, `board.py`, `encoding.py`, `features.py`), native C++ sources and
`libnovazero.so`, weights under `weights/`, frozen configs under `reproduce/`, model card,
license audit and manifest.

Verification (`artifacts/phase4/release_verify.json`): all manifest file hashes match, no
unlisted files, and from `/tmp` the launcher answered `uci` with `id name
NovaZero1_GMStyle`, `isready` → `readyok`, and a legal `bestmove g1f3` to `go movetime 50`.

Engine changes made during Phase 4: `novazero/uci.py` (UCI front-end, time budget split
45% main / 20% verification / overhead, weights loaded before first move),
`novazero/hybrid.py` (`verify_time_limit` so verification searches respect the clock),
native `search.hpp` (persistent per-thread transposition table for timed searches, fresh
table for untimed fixed-depth searches, and 256-node time-check granularity to remove
~20 ms per-search overhead at 50 ms budgets).

## 5. Checks run

- `python -m novazero.human_eval --config configs/phase4_human_eval.yaml` → public metrics
  written.
- `python -m novazero.sealed build --config configs/phase4_sealed.yaml` → sealed set
  built; `python -m novazero.sealed open --config configs/phase4_prereg.yaml` → passed
  16/16; second open refused.
- `python -m novazero.gauntlet --config configs/phase4_gauntlet.yaml` → 24 games,
  `artifacts/phase4/gauntlet.json` + `.pgn`.
- `python -m novazero.release --config configs/phase4_release.yaml --verify` → manifest
  and UCI checks passed.
- `python -m pytest -q` → **58 passed** on the final code (includes
  `tests/test_phase4_release.py` plus all earlier Phase 1-3 tests).

## 6. Open items

- Full-scale NNUE training was not run (no GPU here): `python -m novazero.train --config
  configs/full.yaml` on 1× A100 80GB (or RTX 4090 with batch 8192) after downloading the
  parquet shards.
- Playing strength is weak (gauntlet H0 accepted vs Stockfish Elo 1320 and Skill 0;
  0 wins, 3 draws, 21 losses on the final run, 1.5/24 points).
- Lc0 was not tested (no Linux binary in GitHub release, weights outside allowlist).
- ChessFENS license is undeclared; NNUE weights need retraining on CC0 data before public
  redistribution. Add a project LICENSE before redistribution.
- Sealed hybrid endgame sample is only 3 positions; increase `hybrid.max_positions` for a
  future validation run (a new sealed set would be required for a fresh one-shot test).
- Sealed evaluation was not repeated after the untimed transposition-table determinism
  fix, by design of the one-shot seal (see reproducibility note above).
