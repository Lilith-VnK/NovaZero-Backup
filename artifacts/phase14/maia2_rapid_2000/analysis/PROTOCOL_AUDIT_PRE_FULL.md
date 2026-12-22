# Protocol Audit Before Full Benchmark

Stage audited: **screening** (180 games across 9 models)
Checked: 2026-12-20T16:25:00.884982+00:00
Result: **PASS**

- Expected games: 180; completed: 180; unique game IDs: 180.
- Engine identity verified: 180/180 games.
- Maia-2 SHA256 and Elo inputs 2000/2000 verified in every row; time control 600000+0 verified in every row.
- Opening/color pairing complete for every model (10 openings x 2 colors per model; identical openings across models).
- Terminations: {"checkmate": 152, "fivefold_repetition": 23, "insufficient_material": 1, "stalemate": 4}; time forfeits=0, illegal moves=0, crashes=0.
- Per-move clock logs: 11369 rows, continuity errors=0.
- Preservation (git HEAD, existing artifacts/phase14, release/, backup/, experimental/phase14): {"git_head": true, "artifacts_phase14_existing": true, "release": true, "backup": true, "experimental_phase14": true}.

## Failures

- None; cleared to proceed to Stage C full benchmark.
