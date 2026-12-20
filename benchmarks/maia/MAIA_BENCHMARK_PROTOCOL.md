# NovaZero vs Maia — Benchmark Protocol

Status: **frozen protocol, revision A (2026-12-18)**. Any change to the
execution configuration below starts a *new benchmark series*; results from
different revisions are never mixed in one comparison.

## Purpose

Measure whether NovaZero's playing strength against human-oriented opponents
improves across development phases. Maia is **only an external opponent and
measuring instrument**. It is never used as a trainer, training-data source,
teacher, distillation target, architectural component, or weight source, and
the sealed Maia match results are never used to tune NovaZero.

## Opponents

Official Maia models from the CSSLab release v1.0 (see
`MAIA_MODEL_INVENTORY.md` for exact files and SHA-256 hashes):

- maia-1100, maia-1200, maia-1300, maia-1400, maia-1500

Inference: **lc0 with search disabled** — the documented way to run the classic
Maia models. Each engine is launched as

```
lc0 --weights=maia-<level>.pb.gz
```

with options `Threads=1, Temperature=0, TempDecayMoves=0, TempEndgame=0`
(deterministic top-policy move selection) and every move requested with
`go nodes 1`. This is pure policy inference: no MCTS search, exactly the
configuration the Maia authors describe for playing the models
(https://github.com/CSSLab/maia-chess#how-to-run-maia). Stockfish-based
imitations are not used anywhere.

## NovaZero side

- Three series are benchmarked with this protocol, one per development stage:
  - `phase1_classical` — `release/NovaZero1_GMStyle/` (earliest baseline)
  - `phase5_official` — `release/NovaZero2_GMStyle/` (current official release)
  - `phase7_candidate` — `artifacts/phase7/models/union_h64_selwdl_draw05`
    (previous-phase experimental candidate, run from the repo working tree)
- Budget: fixed **100 ms per move** (`go movetime 100`), single thread.
  A fair-budget comparison: Maia's move choice costs ~10-20 ms of wall time
  (single NN evaluation, no search); NovaZero spends exactly 100 ms thinking.
- Future candidates are added as new `series` entries in
  `configs/maia_bench.yaml` with **no other protocol change**.

## Match construction

- 100 games per (NovaZero series × Maia level). If a level's result remains
  statistically uncertain (CI overlapping the next series), the series is
  extended to 200 games at that level by appending games 101-200.
- Openings: fixed bank of 50 legal mainlines (`benchmarks/maia/openings.py`),
  4-10 plies each, spanning 1.e4 e5, Sicilian, French, Caro-Kann, Closed and
  1.d4/QGD/Slav/Indian complexes, Reti/English. The bank is frozen; it is
  validated for legality by a unit check before every run.
- Game *i* (0-based) uses bank line *i* mod 50. Games 0-49 have NovaZero
  playing the **white** side of the line; games 50-99 have NovaZero playing the
  **black** side of the same line in the same order. Consequences:
  - White/Black counts are exactly equal (50/50 per 100 games).
  - Two series are comparable **position-for-position and colour-for-colour**:
    game 7 of every series is the same opening with NovaZero White.
  - Paired analysis uses (opening, colour) keys across series.
- Seeds: `seed = 20261218` in `configs/maia_bench.yaml`; Maia is deterministic
  (temperature 0); NovaZero engines receive no random seed variation.
- Draw/adjudication: none. Games end naturally; a 120-ply cap stops infinite
  shuffling as a ½-½ (recorded as termination `max_plies_draw`).
- Forfeits: engine crash, timeout (>90 s per move), or illegal move = loss for
  that side, recorded explicitly in `MAIA_MATCH_RESULTS.csv`.

## Execution conditions

- Same machine (this workspace, 16 cores), sequential single-thread engines,
  no other heavy jobs during a match run.
- Hardware change ⇒ new series, never merged with this one.

## Metrics recorded per game

Result, NovaZero score (1/0.5/0), termination type, plies, NovaZero mean and
max move time, illegal-move counts per side, forfeit flags, opening line,
colour, date. Aggregates per (series, level): W/D/L, score %,
Elo = −400·log10(1/p − 1) with 95% CI from the binomial SE of p (with the
derivative of Elo w.r.t. p), White and Black score % separately.

## History and integrity

- Raw per-game CSV (`MAIA_MATCH_RESULTS.csv`) and PGN (`MAIA_MATCHES.pgn`)
  are append-only during a run and preserved forever.
- `MAIA_PROGRESS_HISTORY.csv` gets one row per (series, level); series are
  added, never overwritten.
- Reports (`MAIA_PROGRESS_REPORT.md/.html`) and the progress graph
  (`progress_graph.svg`) are regenerated from the raw CSV only — no hand-edited
  numbers.
- A candidate is never promoted automatically based on Maia results.

## Reproduce

```bash
# build/obtain lc0 + weights once:
bash tools/lc0/build_lc0.sh
ls benchmarks/maia/weights/SHA256SUMS   # verify model hashes

# run all series in the config (append-only):
python3 benchmarks/maia/maia_bench.py --config configs/maia_bench.yaml

# regenerate history/report/graph:
python3 benchmarks/maia/maia_report.py
```
