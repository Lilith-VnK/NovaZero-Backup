# Phase 13 — Benchmark Methodology and Results

## Method

- **Harness**: `experimental/phase12/tools/match.py` (unchanged) plays colour-swapped pairs
  over 12 fixed openings (`novazero.gauntlet.DEFAULT_OPENINGS`), alternating sides, with
  per-game legality checks, W/D/L and Elo with 95% CI, and records overruns/forfeits.
- **Candidate**: `experimental/phase13/engine/nz13` with
  `NZ13_EVALFILE=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13`, built with
  `make -C experimental/phase13/engine` (g++ 12.2, -O3 -march=native, AVX2+FMA).
- **Opponents**:
  - Phase 12 candidate: `experimental/phase12/engine/nz12` with
    `NZ12_EVALFILE=artifacts/phase12/models/main/nnue768_main.nz12` (frozen).
  - Phase 5 official: `python3 -m novazero.uci --model
    release/NovaZero2_GMStyle/weights/nnue_primary.npz --second-model
    release/NovaZero2_GMStyle/weights/nnue_secondary.npz --no-style` (objective mode only;
    release files untouched).
  - Maia: official weights `benchmarks/maia/weights/maia-{1100,1300,1500}.pb.gz` run by
    `tools/lc0/lc0 --weights=...` at the official policy-only configuration (`nodes:1` per
    move); Maia is an opponent/reference only and was never used for training, data,
    distillation or architecture.
- **Budgets**: `go nodes 6000`, `go nodes 12000`, `go movetime 100` (ms) for engine pairs;
  `movetime:100` vs Maia `nodes:1`. 48 games per engine pair (24 per colour-swap pair), 24
  games vs Maia. 10 workers (engines), 6 workers (Maia). Host: 16 CPU, no GPU, CPU only;
  matches for movetime run without competing training jobs.
- **Scripts**: `experimental/phase13/tools/run_benchmarks.sh`,
  `experimental/phase13/tools/run_ablations.sh`; logs in `artifacts/phase13/logs/`.

## Results — candidate `exp_hyb_h128`

| match | budget | W-D-L | score | Elo +/- 95% CI | overruns | forfeits |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| vs `nz12` (Phase 12 candidate) | 6000 nodes | 44-4-0 | 0.9583 | +544.7 +/- 171.9 | 0 | 0 |
| vs `nz12` | 12000 nodes | 44-4-0 | 0.9583 | +544.7 +/- 171.9 | 0 | 0 |
| vs `nz12` | 100 ms | 48-0-0 | 1.0000 | +791.1 +/- 50.2 | 0 | 0 |
| vs Phase 5 official (objective) | 6000 nodes | 44-4-0 | 0.9583 | +544.7 +/- 171.9 | 0 | 0 |
| vs Phase 5 official (objective) | 100 ms | 47-1-0 | 0.9896 | +791.1 +/- 344.1 | 0 | 0 |
| vs Maia 1100 | 100 ms vs nodes 1 | 24-0-0 | 1.0000 | +668.8 +/- 72.5 | 0 | 0 |
| vs Maia 1300 | 100 ms vs nodes 1 | 22-2-0 | 0.9583 | +544.7 +/- 245.7 | 0 | 0 |
| vs Maia 1500 | 100 ms vs nodes 1 | 22-2-0 | 0.9583 | +544.7 +/- 245.7 | 0 | 0 |

Candidate mean move time at 100 ms is 78.8-88.5 ms; 5.4-7.1 ms at 6000 nodes; 10.3 ms at
12000 nodes.

## Reference: Phase 12 and intermediate models

| match | budget | W-D-L | score | Elo +/- 95% CI |
| --- | --- | --- | ---: | ---: |
| `hyb_h128` (407k) vs `nz12` | 6000 nodes | 43-5-0 | 0.9479 | +504.0 +/- 153.6 |
| `hyb_h128` (407k) vs `nz12` | 12000 nodes | 48-0-0 | 1.0000 | +791.1 +/- 50.2 |
| `hyb_h128` (407k) vs `nz12` | 100 ms | 47-1-0 | 0.9896 | +791.1 +/- 344.1 |
| Phase 12 `nz12` vs Maia 1100 | 100 ms vs nodes 1 | 9-4-11 | 0.4583 | -29.0 +/- 130.0 |
| Phase 12 `nz12` vs Maia 1300 | 100 ms vs nodes 1 | 6-5-13 | 0.3542 | -104.4 +/- 130.5 |
| Phase 12 `nz12` vs Maia 1500 | 100 ms vs nodes 1 | 1-4-19 | 0.1250 | -338.0 +/- 168.9 |
| Phase 12 `nz12` vs Phase 5 | 100 ms | 47-1-0 | 0.9896 | +791.1 +/- 344.1 |
| `kb1_h256` (407k) vs `nz12` | 6000 nodes | 19-13-16 | 0.5312 | +21.7 +/- 84.9 |
| `kb8_h128_wd` (407k) vs `nz12` | 6000 nodes | 0-0-48 | 0.0000 | -791.1 +/- 50.2 |

The Phase 12 Maia results are from `artifacts/phase12/benchmarks/` (same Maia
configuration); `nz12_vs_maia1300` was run in Phase 13 under the same conditions for a
complete row.

## Integrity checks

- Every Phase 13 PGN (48 games x engine matches, 24 games x Maia matches) was parsed with
  `python-chess` and replayed from move 1: **0 illegal moves**, all games terminate in
  checkmate, threefold repetition or adjudication-free draw.
- JSON game count equals PGN game count in every match; W/D/L and scores recompute exactly.
- 0 overruns, 0 candidate forfeits, 0 opponent forfeits recorded across all matches.
- Fixed-node search determinism verified (`tests/test_phase13.py`); incremental vs fresh
  evaluation identical including castling; perft matches known values at depths 1-4 for four
  positions.
- Note on interpretation: Maia models are human-like imitation opponents at ~1100-1500
  strength, not a rating calibration for GM strength. Beating them establishes practical
  strength against these reference levels only.

## External sources consulted

- Stockfish NNUE architecture and incremental accumulator:
  https://chessprogramming.org/Stockfish_NNUE ,
  https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html ,
  https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_accumulator.h
- Maia (human-like move prediction):
  https://arxiv.org/abs/2006.01855 ;
  https://www.microsoft.com/en-us/research/project/project-maia/technical-deep-dive/
- Maia-2: https://arxiv.org/abs/2409.20553
- Policy-target Gumbel search reference from earlier Phase research:
  https://openreview.net/forum?id=bERaNdoegnO
