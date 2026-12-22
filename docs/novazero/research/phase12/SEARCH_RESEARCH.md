# Phase 12 — Search Research Notes

Implemented in `experimental/phase12/engine/search.hpp`:

- Transposition table: 24-byte entries, default 64 MB (`Hash` option), depth-preferred
  replacement, mate-distance-adjusted scores.
- Principal variation search (PVS) negamax with aspiration windows and retry on fail.
- Pruning: reverse futility (depth ≤ 6, margin 85×depth), null-move pruning
  (R = 2 + depth/5, depth ≥ 3), late move pruning (`legal > 3 + depth²`),
  futility pruning at low depth, late move reductions
  (`0.75 + ln(depth)·ln(move)/2.25`, reduced less for PV/history moves).
- Move ordering: TT move, SEE-sorted captures (>0), killer moves, countermove, history.
- Quiescence: SEE ≥ 0 captures, delta pruning (180 cp), check evasions; check extension
  (`if in_check: depth++`; noted as a possible risk on long checking lines, acceptable in
  tests).
- Time management: `movetime` hard limit mt−4 ms and soft 0.8·mt; `wtime/btime/winc/binc`.
- Determinism: fixed `nodes` limit gives identical bestmove across runs; the 0-overrun
  benchmark result (0/48 games at 100 ms) shows the time guard holds.

Known limitations for future work: no MultiPV, no singular extensions, no threat
features in move ordering, no corrected history, single-threaded search in matches,
64 MB hash only. Endgame tablebases are absent, so endgame losses come from both the
value net and the search.
