# Independent External Validation: Stockfish Anchors and Maia

All results use the corrected protocol `phase13_corrected_v1`
(`experimental/phase13/tools/match_v2.py`), current binary
`81bd03d6...`, candidate `exp_hyb_h128` (`bdcf16b4...`), seed 13, 16 vCPU host,
zero forfeits/illegal moves/overruns.

## Stockfish UCI_Elo anchors (Stage C)

Engine: Stockfish 19 (`tools/stockfish/stockfish/stockfish-linux-x86-64-universal`,
SHA-256 `0f83d24c...`), options `UCI_LimitStrength=true`, `UCI_Elo=<level>`,
`Threads=1`, `Hash=16`. Time control: 100 ms/move for both sides. 200 games per
anchor = 100 frozen openings x 2 colors (`phase13_100`, including the frozen Maia 50).

| Anchor | W-D-L | Score | Elo | CI95 |
|---|---|---:|---:|---|
| UCI_Elo 1320 | 193-4-3 | 0.9750 | +579.7 | 462.3..728.2 |
| UCI_Elo 1600 | 154-24-22 | 0.8300 | +235.1 | 180.4..293.3 |
| UCI_Elo 2000 | 94-41-65 | 0.5725 | +42.0 | -2.0..86.5 |

Interpretation: credible strength around the 2000-Elo anchor, clearly below
Grandmaster level. The 2000 anchor CI crosses zero, so no positive lower bound is
claimed there. `anchors/ANCHOR_COMMANDS.txt` records the exact commands;
PGNs/JSONs and logs are in `artifacts/phase13/completion/anchors/`.

## Frozen Maia progress benchmark (Stage D)

Protocol revision A (`benchmarks/maia/MAIA_BENCHMARK_PROTOCOL.md`), config
`configs/maia_bench.yaml` with isolated `phase13_candidate` series added (no changes
to games, levels, time control, openings, seed or Maia options). lc0 at
`tools/lc0/lc0` (hash in `MAIA_EXECUTION_METADATA.json`), Maia pure policy
`go nodes 1` with Temperature/TempDecayMoves/TempEndgame = 0, Threads=1; weights
verified against `benchmarks/maia/weights/SHA256SUMS`. NovaZero `go movetime 100`.
100 games per level, fixed seed 20261218, balanced colors, frozen opening bank.
Full results in `benchmarks/maia/results/` (CSV, PGN, per-level summaries, metadata).

| Maia level | W-D-L | Score | White / Black |
|---|---:|---:|---|
| 1100 | 98-2-0 | 99.0% | 99.0% / 99.0% |
| 1300 | 96-4-0 | 98.0% | 98.0% / 98.0% |
| 1500 | 89-10-1 | 94.0% | 96.0% / 92.0% |

Total 300 games, 0 forfeits, 0 illegal moves, 0 overruns. Exact numbers are in
`benchmarks/maia/results/summary_phase13_candidate_maia*.json`,
`MAIA_MATCH_RESULTS.csv`, `MAIA_PROGRESS_REPORT.md` and `verification.json`.

Historical note: the Phase 13 interim doc reported 24-game Maia matches under the old
harness; those are superseded by the frozen 300-game series. Phase 1/5/7 Maia series
had no stored results and were not run in this completion.
