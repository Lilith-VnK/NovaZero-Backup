# Phase 12 — Architecture Comparison

| aspect | Phase 5-11 (Python + native pieces) | Phase 12 experimental `nz12` |
| --- | --- | --- |
| language / speed | Python UCI loop, numpy evaluation | C++17 bitboard engine, single-thread search |
| search | small alpha-beta/MCTS hybrids; depth 2.5 at 6000 nodes, 4.75 at 100 ms (Phase 5 probe) | PVS + TT (64 MB) + aspiration + RFP + NMP + LMR + futility + LMP + SEE ordering + qsearch; depth 5 at 6000 nodes on startpos, depth 8 at `go depth 8` |
| evaluation | 41,601-feature HalfKP net, H=32/64, trained on game WDL | 768-feature side-to-move piece-square net, H=256, trained on Stockfish depth-10 cp |
| value label | noisy game WDL (held-out CE 1.13-1.19, worse than constant prior 1.0973) | Stockfish depth-10 cp (`artifacts/phase12/datasets/nnue_sf10`) |
| incremental eval | numpy recompute | AVX2+FMA incremental accumulator add/sub on `make` |
| policy / style | style head + margin selection in Python | none yet (experimental gap) |
| data | GM games (`union_v3`, `gm_broadcast_v3/v4`) | same FENs, SF-distilled labels |
| portability | reference only | standalone binary `experimental/phase12/engine/nz12`, `.nz12` weights |

## Measured head-to-head (candidate `main` model, 48 games per cell, paired openings)

| match | score W-D-L | Elo ± 95% CI | overruns | forfeits |
| --- | --- | --- | ---: | ---: |
| nz12 vs Phase 5 objective, 6000 nodes | 0.9792 (46-2-0) | +668.8 ± 243.3 | 0 | 0 |
| nz12 vs Phase 5 objective, 12000 nodes | 1.0000 (48-0-0) | +791.1 ± 50.2 (capped score) | 0 | 0 |
| nz12 vs Phase 5 objective, 100 ms | 0.9896 (47-1-0) | +791.1 ± 344.1 | 0 | 0 |

## External strength and diagnostic evaluations

| test | result |
| --- | --- |
| vs Maia 1500, 24 games, nz12 100 ms vs Maia 1 node | 1-4-19, score 0.125, −338.0 ± 168.9 Elo |
| vs Maia 1100, 24 games, same conditions | 9-4-11, score 0.458, −29.0 ± 130.0 Elo |
| tactical subset (90 positions, \|SF cp\| ≥ 250), 6000 nodes | mean loss 394.9 cp, median 81, hit ≤50 cp 42.2%, blunder >200 cp 27.8%, mates found 2/2 |
| endgame b3 (150 pos) | mean loss 123.5 cp, median 36, hit 58.0%, blunder 23.3% |
| endgame b4 (150 pos) | mean loss 119.5 cp, median 23, hit 63.3%, blunder 18.0% |
| GM identity `gm_v3_test` (100 pos) | candidate mean loss vs SF depth-10 248.1 cp, human top move 23.8 cp, top-1 human agreement 0.29 |
| GM identity `gm_v4_test` (100 pos) | candidate mean loss 178.3 cp, human top move 129.5 cp, top-1 agreement 0.29 |

Interpretation: search speed and distilled evaluation make `nz12` dramatically stronger than
the current official Phase 5 engine, but the absolute level is far below Maia 1500 and the
value net has weak middlegame/endgame calibration. The human-agreement numbers come from
search only — there is no policy head yet.
