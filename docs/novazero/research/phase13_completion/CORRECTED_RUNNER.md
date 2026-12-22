# Phase 13 Corrected Benchmark Protocol (`phase13_corrected_v1`)

Implementation: `experimental/phase13/tools/match_v2.py`,
`experimental/phase13/tools/openings_bank.py`,
tests: `tests/test_phase13_completion.py`.

## Defects fixed relative to Phase 12 runner

- Every `position` command carries the complete move history after the opening.
- `setoption` values are sent and verified against the engine's declared options.
- Forfeits, illegal moves and overruns are tracked for both candidate and opponent.
- Engine identity, binary SHA-256, command line, environment and options are recorded per side.
- UCI transcripts can be saved per game; PGN headers record protocol, TC, seed and colors.
- Elo intervals use a likelihood-based score model (`profile_likelihood_score`), with
  `elo_ci95_low` / `elo_ci95_high` fields (unbounded intervals stay `null` on one side).

## Opening bank and pairing

- `phase13_100` = frozen Maia 50 openings + `EXTRA_50` (100 verified legal lines, no duplicates).
- 96-game matches use 48 openings x 2 colors (48 candidate white, 48 candidate black).
- 200-game anchor matches use 100 openings x 2 colors (100 each color).
- Seeds and opening banks are stored in every result JSON.

## Integrity checks performed on every stored result

`experimental/phase13/tools/verify_completion.py` re-reads each completion JSON and its PGN,
replays every PGN move from the initial FEN/opening, compares `opening + record moves` with
the PGN move list, recomputes W/D/L and score from per-game records, verifies zero
forfeits/illegal moves/overruns, and checks the recorded binary hashes are known
current or pre-rebuild binaries. Results are written to
`artifacts/phase13/completion/verification.json`.

## Regression tests

`tests/test_phase13_completion.py` covers full move-history commands, setoption handling,
Elo CI boundaries, opening-bank legality/uniqueness, Maia config checkpoint hashing,
policy-wrapper searchmoves injection/normalisation, and engine `searchmoves` honouring.
