# NovaZero — Phase 14 terkuat vs Phase 13 stable (head-to-head)

- Generated: 2026-12-21T22:17:57Z
- Phase 14 (candidate): `phase14_exp_hyb_h128_sf12` — engine `experimental/phase14/engine/nz14`
- Weights: `artifacts/phase14/models/exp_hyb_h128_sf12/nnue.nz14` sha256 `9ccb937e65cc5d44a6348b56b96d0ccce2fd0cf8384f962d3b628d8c401baeba`
- Phase 13 stable (opponent): `phase13_stable_NovaZero3_GMStyle` — engine `release/NovaZero3_GMStyle/engine/nz13`
- Weights: `release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13` sha256 `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`
- Protocol: `phase13_corrected_v1 (clock time control via UCI wtime/btime)`; 100 games per time control (50 openings x 2 colors), `--max-plies 400`, seed 20261221

## Per time control (Phase 14 perspective)

| TC | Games | W-D-L | Score | Score 95% CI | Elo | Elo 95% CI | White score | Black score | P14 time forfeits | P13 time forfeits |
|---|---|---|---|---|---|---|---|---|---|---|
| 600+0 | 100 | 41-13-46 | 0.4750 | 0.387..0.570 | -15.4 | -79.9..48.7 | 0.520 | 0.430 | 1 | 2 |
| 180+0 | 100 | 30-28-42 | 0.4400 | 0.368..0.540 | -32.7 | -93.6..27.6 | 0.430 | 0.450 | 0 | 1 |
| 60+0 | 100 | 51-15-34 | 0.5850 | 0.483..0.662 | 51.7 | -12.1..116.7 | 0.600 | 0.570 | 0 | 3 |

## Per time control details

### 600+0 (`tc_10_0`)
- Terminations: {"checkmate": 84, "fifty_moves": 4, "insufficient_material": 2, "threefold_repetition": 7, "time_forfeit": 3}
- Illegal moves: Phase 14 0, Phase 13 0
- Mean move time: Phase 14 8.7473 s, Phase 13 8.8297 s
- Result: `artifacts/phase14/h2h_phase13_stable_duel/tc_10_0/result.json`, PGN: `artifacts/phase14/h2h_phase13_stable_duel/tc_10_0/games.pgn`

### 180+0 (`tc_3_0`)
- Terminations: {"checkmate": 71, "fifty_moves": 5, "insufficient_material": 5, "threefold_repetition": 18, "time_forfeit": 1}
- Illegal moves: Phase 14 0, Phase 13 0
- Mean move time: Phase 14 2.6554 s, Phase 13 2.6586 s
- Result: `artifacts/phase14/h2h_phase13_stable_duel/tc_3_0/result.json`, PGN: `artifacts/phase14/h2h_phase13_stable_duel/tc_3_0/games.pgn`

### 60+0 (`tc_1_0`)
- Terminations: {"checkmate": 82, "fifty_moves": 4, "insufficient_material": 1, "threefold_repetition": 10, "time_forfeit": 3}
- Illegal moves: Phase 14 0, Phase 13 0
- Mean move time: Phase 14 0.9159 s, Phase 13 0.9295 s
- Result: `artifacts/phase14/h2h_phase13_stable_duel/tc_1_0/result.json`, PGN: `artifacts/phase14/h2h_phase13_stable_duel/tc_1_0/games.pgn`

## Pooled (300 games, all time controls; descriptive only)
- W-D-L 122-56-122, score 0.5000, Elo -0.0 (95% CI -36.1..36.1)
