# Technology Decision Records

Each record: context, decision, alternatives, evidence, consequences. Updated as experiments complete.

---

## DDR-1: Phase 1 engine core is Python alpha-beta + classical baseline

- **Context**: No existing NovaZero code (repository started with README only). Objective requires verified legality
  and a measurable baseline before neural work.
- **Decision**: implement own bitboard/Python legal move generator (`novazero/board.py`), classical evaluator, and
  PVS alpha-beta with quiescence + TT + ordering. Cross-check perft with `python-chess` (test-only dependency).
- **Alternatives**: (a) use `python-chess` inside the engine — rejected: too slow for search, hides legal-move and
  state logic we need to optimise later; (b) write C++ now — deferred: no proven design yet, Python gives faster
  iteration and the smoke-scale evaluation is feasible; a native rewrite is Phase 2 with a measurable throughput target.
- **Evidence**: perft suite results in `artifacts/perft.json`; python-chess cross-check in tests.
- **Consequences**: node rates are low (hundreds to low thousands nodes/s); all Phase 1 claims are relative at equal
  depth.

## DDR-2: Phase 1 neural evaluator = NNUE-style sparse feature transformer + MLP with WDL and policy heads

- **Context**: Need a trainable evaluator that can be used inside search at CPU speed and matches available labels.
- **Decision**: half-king sparse features (40960) -> EmbeddingBag sum (H) -> ReLU -> Linear(H,H2) -> ReLU -> WDL(3)
  and policy(1858). Trained in PyTorch; exported to numpy for search inference.
- **Alternatives**: (a) dense board tensor CNN (Lc0-like) — rejected for Phase 1: GPU needed, slow per node;
  (b) classical handcrafted only — kept as baseline, insufficient for policy;
  (c) transformer — deferred (data/compute not available; tested as style model in Phase 3).
- **Evidence**: architecture shape follows inspected Stockfish NNUE (S01: L1=1024, L2=32, L3=32) and fits S11 data
  labels (WDL + 1858 policy). Benefit over baseline is measured by `evaluate.py`; see DDR-5 for results.
- **Consequences**: inference is a sparse sum + two small matmuls in numpy; no incremental accumulator yet (Phase 2
  adds it natively).

## DDR-3: Training stack and full-run hardware

- **Context**: Need config-driven reproducible training; this machine has 4 CPU cores and no GPU
  (`torch.cuda.is_available() == False`, torch 2.16.0+cpu).
- **Decision**: PyTorch training (`novazero/train.py`), YAML configs (`configs/smoke.yaml`, `configs/full.yaml`),
  AdamW, seeded, checkpointing, AMP (CUDA bf16) flag, metrics JSONL/JSON, checkpoint export npz.
  - Smoke command: `python -m novazero.train --config configs/smoke.yaml` (~ minutes on CPU, tiny subset).
  - Full command (GPU): `python -m novazero.train --config configs/full.yaml` on 1x A100 80GB (or RTX 4090 24GB with
    reduced batch), data = N shards of S11 parquet (e.g. 50M rows), H=1024.
- **Consequences**: only smoke-scale numbers are reported here; full-run numbers require the GPU.

## DDR-4: Dataset and split policy

- **Context**: pgnmentor.com (GM PGNs) blocked by egress policy; Hugging Face datasets accessible.
- **Decision**: use `Maxlegrec/ChessFENS` revision `0d8d4e6bbda49d42e84c3272be026701659a457c`, parquet row groups from
  `dataset-00000.parquet`; a manifest (revision, row ranges, row counts, SHA-256, leakage check) is written to
  `artifacts/data/manifest.json`; prepared splits stored as npz. Split by position cluster (piece placement + stm)
  with deterministic hash; frozen test split. `configs/smoke.yaml` uses a small deterministic slice; `full.yaml`
  can stream additional shards.
- **Alternatives**: generate own self-play data (Phase 2; smaller/weaker labels now), download Lichess PGNs
  (database.lichess.org not on allowlist).
- **Consequences**: policy targets are Lc0-style strong-engine preferences, not human moves; data is white-to-move
  only, so mirror augmentation is used.

## DDR-5: Phase 1 measured results (from this workspace's runs, 2026-12-17)

All numbers come from files under `artifacts/` generated on CPU (4 cores, no GPU); see the files for full detail.

- **Perft** (`artifacts/perft.json`): every depth of the 6-position suite exact (startpos d4 = 197281,
  kiwipete d3 = 97862, pos3 d4 = 43238, pos4 d3 = 9467, pos5 d3 = 62379, pos6 d3 = 89890).
- **Data** (`artifacts/data_smoke/manifest.json`): ChessFENS row group 0, first 20000 rows; splits
  train 13426 / val 2881 / test 2800; zero shared clusters across splits; some rows skipped for
  inconsistent castling rights (dataset pseudo-castling entries) — counted in manifest `stats`.
- **Model** (`artifacts/smoke/metrics.json`): 5.37M params (40960 x 128 embedding + MLP, WDL + 1858 policy heads),
  seed 1234, 1272 steps, 32.9 s CPU, AMP inactive (no CUDA).
- **Frozen-test metrics** (`artifacts/smoke/eval.json`, n = 2800):
  - WDL: model logloss 1.0804 / Brier 0.2399 / acc 0.5475 vs constant prior 1.0796 / 0.2393 / 0.5500
    -> **no gain over the prior at smoke scale** (honest negative: 20k rows, 5M params, CPU minutes).
  - Policy: model CE 3.062 vs uniform 3.154; top-1 13.07% vs uniform 6.74%; top-3 29.86% vs 17.74%
    -> policy head learns the target move distribution on the frozen test set.
  - WDL-only ablation (`artifacts/smoke_wdl_only`, same config, `train_policy: false`): test logloss 1.0781 /
    Brier 0.2370 / acc 0.5264 vs joint 1.0804 / 0.2399 / 0.5475 -> WDL-only is marginally better on logloss,
    joint better on accuracy; neither beats the constant prior. H3 inconclusive; no evidence policy training helps WDL.
- **Policy-ordering ablation** (`artifacts/smoke/ablation.json`, 24 test positions, depth 3, NNUE eval):
  mean nodes without policy 15813 vs with policy 16356 (ratio 1.152), top-1 move agreement 95.8%.
  -> **H2 rejected at this scale**: the policy prior increases nodes at fixed depth; do not enable by default.
- **Head-to-head match** (`artifacts/smoke/match.json`): classical material+PST vs NNUE eval, depth 2,
  node limit 20000/move, 6 openings x 2 colours, 60-ply cap: classical wins 11, draws 1, NNUE 0
  (score 0.958, Elo +545 +/- 251 for classical). -> **H1 not supported at smoke scale**; the tiny undersized
  evaluator is tactically weaker than the classical baseline at depth 2. Not a rejection of the NNUE class
  (Stockfish/Ethereal evidence, S01/S06) — a result of data/compute scale, to be retested with the full GPU recipe.
- **Decisions**: keep classical eval as the default Phase 1 evaluation; NNUE pipeline stays as infrastructure
  for Phase 2 (native incremental evaluator + larger data). Policy head kept for its distribution metrics;
  policy move-ordering is off by default until it shows a node reduction on a stronger model.
- **Full-run gap**: the GPU recipe in `configs/full.yaml` was not run here (no GPU).

## DDR-6: Deferred technologies (with trigger conditions)

| Technology | Trigger to revisit |
|---|---|
| C++/Rust native movegen + incremental NNUE | Python search becomes the bottleneck for meaningful Elo tests (Phase 2 start) |
| MCTS/PUCT search | stable policy/value net + native search exists; run H5 |
| Transformer / attention evaluator | GPU training available; compare vs NNUE at equal training compute |
| Threat/pair inputs | accumulated ≥10M training positions; test loss delta on frozen val |
| Tablebases (Fathom) | endgame phase dataset / match analysis needs perfect play |
| Style-conditioned policy (Maia-family data) | data license verified; human games accessible |
| Quantization / SIMD accumulators | native evaluator implemented |

## DDR-7: Native C++ NNUE + PVS + PUCT self-play + replay RL (Phase 2)

- **Context**: Phase 1 Python search ran at ~16k nodes/s at depth 3 and the Python evaluator recomputed
  the full policy head on every call; Phase 2 needed a fast incremental evaluator and a self-play loop.
- **Decision**: move the hot path to C++17 (`native/`, built with `-O3 -march=native -mavx2 -mfma -fopenmp`,
  ctypes ABI): mailbox legal movegen, dual-perspective half-king accumulator updated incrementally per
  move, AVX2/FMA forward pass, PVS with quiescence/TT/killers/history, PUCT MCTS self-play with Dirichlet
  root noise and temperature sampling. RL fine-tunes the PyTorch model from native self-play visits + game
  results mixed with a supervised train-split replay buffer (95%); promotion is gated on frozen val loss
  (WDL logloss + policy CE), test split reported once.
- **Alternatives**: keep Python + numpy (too slow, 38x fewer nodes/s); Rust (comparable; C++ picked for
  AVX2 intrinsics and simple ctypes ABI); pure MCTS at play time (kept as a generator option, not used
  for match play yet); full fine-tune from self-play only (rejected by gate at smoke scale).
- **Measured** (`artifacts/benchmark_phase2.json`, `artifacts/rl_smoke/metrics.json`): perft exact and
  equal to Python; eval/policy parity < 1e-4; search 598.7k vs 15.9k nodes/s (37.7x); fixed-time match
  at 0.1 s/move: native 7-0-5 vs Phase 1 Python engine, +231.9 +/- 123.5 Elo; RL cycle promoted:
  val gate 4.09438 -> 4.08430, test WDL logloss 1.08037 -> 1.07914, test policy CE 3.06215 -> 3.05021.
  Earlier 50%-replay, 48-sim attempt rejected by the gate and preserved in
  `artifacts/rl_smoke_attempt1_negative.json`.
- **Consequences**: native library is the default hot path for Phase 3 search/eval work; self-play and RL
  conclusions remain smoke-scale until the GPU full run exists. Revisit native pruning (null-move, LMR,
  futility) and stronger self-play sims in Phase 3.
