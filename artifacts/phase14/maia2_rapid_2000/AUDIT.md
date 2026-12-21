# Protocol and Fairness Audit — Phase 14 vs Maia-2 Rapid 2000

Generated: 2026-12-20T18:23:08.077242+00:00
Overall: **PASS**

## Checks

- Maia-2 asset verified against required SHA256 `65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997`: every full row records this hash and Elo conditioning 2000/2000.
- Engine identity: `1800/1800` full games verified the loaded NNUE by comparing engine `eval` on the probe FEN (`r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4`) against the Python reference evaluator (`|diff| <= 1 cp`); per-game log in `logs/engine_game_verification_full.jsonl`, model-level probe output in `logs/engine_loading_verification.jsonl`.
- Models: 9 distinct evaluable checkpoints, all with full 200-game results and unique weight SHA256 hashes; provenance separated into clean/superseded/smoke.
- Time control: every full game uses initial clock 600000 ms, increment 0 ms; exact UCI command template `go wtime {wtime} btime {btime} winc 0 binc 0`; NovaZero soft budget `max(100 ms, remaining * 0.0015)` via UCI `stop`; hard forfeit at remaining clock 0. Per-move clock logs: 123023 rows, continuity errors: 0.
- Color balance: each model has 100 games as White and 100 as Black over all 100 openings (both colors per opening).
- Games: 1800/1800 expected full games; no duplicate IDs; no silently discarded games; all terminations classified: {"checkmate": 1523, "fivefold_repetition": 239, "insufficient_material": 8, "stalemate": 30}.
- Visibility of failures: time forfeits=0, illegal moves=0, crashes=0.
- Maia-2 assistance: pure official `maia2.inference.inference_each` legal-move-masked policy, deterministic argmax (temperature 0.0), no search/Stockfish/alpha-beta.
- PGNs: per-model full PGN files in `pgn/`; counts `{"full_clean_exp_hyb2_h128_sf12.pgn": 200, "full_clean_exp_hyb_h128_sf12.pgn": 200, "full_clean_exp_hyb_h128_sf12_wdl.pgn": 200, "full_exp_hyb2_h128_sf10.pgn": 200, "full_exp_hyb2_h128_sf12.pgn": 200, "full_exp_hyb_h128_sf12.pgn": 200, "full_exp_hyb_h128_sf12_wdl.pgn": 200, "full_smoke_hyb2.pgn": 200, "full_smoke_hybrid.pgn": 200}`; replayed 1800 games, legality/result errors: 0
- Historical preservation: git HEAD `11970393eb4a543f8f7321af4c77cafb51d9afbe` unchanged; trees unchanged: `{"git_head": true, "artifacts_phase14_existing": true, "release": true, "backup": true, "experimental_phase14": true}`.

## Configuration hashes

- CONFIG.yaml SHA256: `9a2b880e739d9c8e336d1d05b9ad3b5f4df4a2a9f16c55cdd97b2c9d1dbc3ab7`
- Opening suite SHA256: `0fe18959bb426b66b979330b0dcbb66f7fc06de8fed6ff6c1330765c23ec34e2`
- Engine binary SHA256: `469a917bd000bfdc3bd88d57c145ba0ac4b0e40d9ee41c9ec604ad0a5ded0042`

## Failures

- None.
