# Phase 14 Architecture Report

## Engine

Phase 14 uses the experimental C++17 UCI engine `experimental/phase14/engine/nz14`
(`board.hpp`, `nnue.hpp`, `search.hpp`, `uci.cpp`). A clean rebuild from these sources is
byte-identical to the checked-in binary: sha256
`469a917bd000bfdc3bd88d57c145ba0ac4b0e40d9ee41c9ec604ad0a5ded0042`.

- **Search**: alpha-beta negamax with PVS, transposition table, aspiration windows,
  late-move reductions, null-move pruning, futility/RFP/SEE pruning, history ordering with
  optional history malus, quiescence search, and a strict fixed-node limit. Fixed-node
  searches are deterministic.
- **Tunable UCI options**: `HistMalus`, `LMPQuad`, `LMRBaseM`, `LMRDivM`, `SeePruneDepth`,
  `SeePruneMargin`, `RFPMargin`, `NMPRBase`, plus other search parameters. RFPMargin
  default is 85.
- **Evaluation / NNUE**: loads Phase 13 `.nz13` weights (used for the H128 baseline) and
  Phase 14 `.nz14` weights via `NZ14_EVALFILE`.
  - `hybrid` (E1/E2): 1,728 king-relative piece-square inputs, hidden 128 -> 32, scale 100.
  - `hyb2` (E3): 14,016 inputs (hybrid 1,728 + 8 king buckets x 1,728), hidden 128 -> 32,
    scale 100.

## Phase 14 tooling changes

- `experimental/phase14/tools/benchmarks14.py`:
  - `UciCand.analyse` now prefixes `go ` when the caller passes a bare limit such as
    `nodes 6000`; the missing prefix made nz14 ignore the command and stall benchmark
    workers.
  - `_run_init` now sets the module-global `_W_CHILD_DEPTH` used by `_run_chunk`
    (previously an unset global).
- `tests/test_phase14.py`: added `test_uci_cand_analyse_sends_go_prefix`.
- `experimental/phase14/tools/verify_phase14.py`: requires the six Phase 14 reports at their
  documented flat paths and checks `models_clean` checkpoints as well as `models`.
- No search-behaviour source change was adopted in this continuation; the search ablation
  was evaluation-only (see `PHASE14_SEARCH_REPORT.md`).
