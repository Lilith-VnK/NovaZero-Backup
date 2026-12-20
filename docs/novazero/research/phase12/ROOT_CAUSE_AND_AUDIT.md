# Phase 12 — Root-Cause, Audit and Postmortem

## Preservation

`experimental/phase12/tools/audit.py` hashed 977 files from Phases 5-11 into
`artifacts/phase12/preservation/baseline_hashes.json`. All 58 files listed in the Phase 11
manifest match; the final `summary.py` re-verification reports 977 files, 0 mismatched,
0 missing. The official release `release/NovaZero2_GMStyle/` was not edited.

## Root causes found in the Phase 5-11 foundation (`artifacts/phase12/audit.json`)

1. **Noisy training target.** The held-out value cross-entropy of the Phase 9-11 nets
   (reported 1.1317-1.1898) is **worse than a constant class-prior predictor**
   (CE 1.0973 on `artifacts/phase6/union_v3/val.npz`, 18,871 rows; uniform is 1.0986).
   The net learned little beyond the prior from GM game results alone.
2. **Tiny feature set and net.** HalfKP-style 41,601-feature input with a 32/64-wide hidden
   layer trained on ~400k correlated GM plies cannot fit a useful value function.
3. **Shallow search.** A UCI probe of the Phase 5 release (objective, `--no-style`)
   reached mean depth **2.5** at `go nodes 6000` (range 2-3) and mean depth **4.75** at
   `go movetime 100` (range 4-5). Missing modern pruning/ordering dominates play quality.
4. **Style margin confound.** Style candidate-set width at `ObjectiveMarginCp=40` ranged
   from 1.62 (T=0.5) to 20.38 (T=4.0) versus 5.17 for Phase 5, mixing temperature and
   margin effects.
5. **No distilled value data, no policy head with quality search, no oracle-labelled
   tactical/endgame bank.**

## Hardware audit

16 CPU cores, 12 GB RAM, Linux gVisor, Python 3.11.2, **no GPU**. All training and
benchmarks in Phase 12 ran on CPU.

## What Phase 12 changed

- Distilled value labels: Stockfish 19 depth-10 centipawns for every row of
  `union_v3` train/val and the frozen `v4`/`b3`/`b4` test sets (see `DATASET_RESEARCH.md`).
- A standalone C++17 bitboard engine `experimental/phase12/engine/nz12` (incremental AVX2
  NNUE accumulator, PVS alpha-beta with TT, aspiration, NMP, RFP, LMR, futility, SEE
  move ordering, quiescence, time/nodes management) and a 768-piece-square side-to-move
  value net exported as `.nz12`.
- Honest evaluation on frozen test sets against Stockfish oracle, plus match, tactical,
  endgame and GM-identity protocols.

## Postmortem of Phase 11 claims

- Phase 11 reported objective improvements of +29 to +58 Elo at 6000 nodes against Phase 5
  but none survived two-budget confirmation; the audit confirms the reported val logloss was
  worse than a constant prior. The Phase 12 rebuild does not rely on those value nets.
- The earlier 0.9% endgame figure for `union_v3` was a misread of `data_gm_v4`; the real
  figure is ~9.06% (Phase 10 audit, preserved).
