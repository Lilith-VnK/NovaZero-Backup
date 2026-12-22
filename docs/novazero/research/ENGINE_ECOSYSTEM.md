# Chess Engine Ecosystem

Research status: `understood` for inspected open-source engines; `discovered` for closed engines (no internal claims).
Every fact below cites the source registry (`SOURCE_REGISTRY.md`). Where source code was unavailable we say so.

## 1. Alpha-beta + NNUE family (classical search, neural evaluation)

### Stockfish (S01) — C++, GPL-3.0
- **Architecture**: UCI alpha-beta engine; hybrid "classical search + NNUE evaluation" (S01 `src/evaluate.cpp` calls the
  NNUE network and then applies material / rule50 scaling).
- **Evaluation**: NNUE with several feature sets concatenated: PSQ (piece-square), Threat, and Pair feature sets
  (`nnue_feature_transformer.h` lines 81-85: `InputDimensions = PsqDimensions + ThreatAndPpDimensions`;
  `OutputDimensions = HalfDimensions`). Architecture header: `L1 = 1024`, `L2 = 32`, `L3 = 32`
  (`nnue_architecture.h` lines 45-47). So: sparse feature transformer (1024 wide) -> small dense layers.
- **Search**: negamax/PVS with iterative deepening, aspiration windows (search.cpp lines ~396-428), transposition
  table with `ttPv`, correction history, late move reductions (precomputed `reductions` table), continuation history,
  null-move pruning, futility/reverse futility, ProbCut, singular extensions, SEE, killers/history, multi-threading
  (threads share TT; history init per NUMA node).
- **Training**: separate `nnue-pytorch` repo (S03); data is self-play/game positions with Stockfish-evaluated targets.
- **Strengths**: top classical strength, very high nodes/s (incremental accumulator, SIMD, multithread), mature tuning.
- **Limitations**: GPL-3.0 copyleft; enormous engineering effort to match; search heuristics are empirically tuned,
  not principled; no human-style model.
- **Reusable for NovaZero**: feature-transformer + tiny dense head shape; incremental accumulator idea; PVS with
  aspiration + TT + history ordering; the separation "NNUE = eval, alpha-beta = search".

### Ethereal (S06) — C, GPL-3.0
- README: "UCI-compliant chess engine operating under the alpha-beta framework, paired with a Neural Network for
  positional evaluations"; moved commercial with NNUE; uses Syzygy tablebases via forked Fathom (MIT).
- **Reusable**: clean small NNUE alpha-beta reference; tablebase integration via Fathom.

### Berserk (S07) — C, repository license
- README enumerates search: negamax, PVS, quiescence, iterative deepening, TT, aspiration windows, internal iterative
  reductions, reverse futility pruning, razoring, null-move pruning, ProbCut, futility pruning + LMP, history pruning,
  SEE pruning, LMR, killer heuristic.
- **Reusable**: this list is a good baseline feature checklist for the Phase 2 search.

### PlentyChess (S08) — C++ (README)
- "efficiently updated neural network (NNUE) for evaluation"; "innovative threat-input network trained on 15+ billion
  self-generated chess positions (both standard and fischer random chess), using self-distillation techniques for part
  of the training, and bullet as the training library"; uses Fathom tablebases.
- **Reusable**: threat inputs, self-distillation from own search labels, large-scale self-generated data recipe.

### RubiChess (S09) — C/C++, GPL-3.0
- README: NNUE supported since 1.9 and default since 2.0; `Use_NNUE` option switches to handcrafted evaluation;
  separate weight files (`NNUENetpath`); builds for sse2/ssse3/POPCNT/AVX2/BMI2/AVX-512; credits Stockfish, Ethereal,
  Berserk, Koivisto, Laser, Pirarucu.
- **Reusable**: keep a handcrafted evaluator as fallback/ablation; CPU-feature-specific builds matter for NNUE speed.

### ShashChess (S10) — C++ Stockfish derivative, GPL-3.0
- README: derived from Stockfish family; evaluation collaboration between Leela Chess Zero and Stockfish; applies
  Alexander Shashin's theory to choose algorithms per position type — Tal (attack), Capablanca (positional),
  Petrosian (prophylaxis), and mixed types; mentions Q/S reinforcement learning during search.
- **Reusable for NovaZero**: directly relevant to the "adaptive GM style" objective — position-type classification
  driving different search/evaluation behaviour. Status: hypothesis only; ShashChess does not publish an ablation
  proving each style algorithm gives strength. NovaZero must measure this itself.

### Ethereal's siblings / other risk note
- Ethereal, Berserk, RubiChess, PlentyChess share the same architectural pattern (alpha-beta + NNUE). Their strength
  differences come from tuning, feature sets, data and search details; we must not attribute strength to any single
  component without ablation (section 11 of the directive).

## 2. MCTS + neural network family

### Leela Chess Zero (LCZero / lc0) (S02) — C++, GPL-3.0
- **Architecture**: UCI engine playing via neural network + MCTS/PUCT search (`src/search/classic/search.cc`:
  `ApplyDirichletNoise`, `ComputeCpuct`, `edge.GetQ(fpu, draw_score) + edge.GetU(U_coeff)`).
- **Input representation**: `kInputPlanes = 112`, `kMoveHistory = 8` (encoder.h). Position history (8 plies) plus
  auxiliary planes (castling, repetition, 50-move, etc.).
- **Policy**: 1858-entry move space (`kMoveStrs` in encoder.cc); castling encoded as king-captures-own-rook
  (`e1h1`/`e1a1`, confirmed against dataset S11); promotion to knight is the 4-char form (`a7a8`), other promotions
  suffixed `q`/`r`/`b` (`MoveFromNNIndex` uses the 5th char as promotion piece).
- **Backends**: multiple inference backends (eigen, blas, cudnn, onnx, xla, etc.) — network evaluation is a separate
  backend interface.
- **Training**: self-play games generated by lc0, training server + training client (external to this repo).
- **Strengths**: strongest pure-neural engine; deals well with long-term strategy and uncertainty; no evaluation
  handcrafting.
- **Limitations**: expensive inference (GPU), low node rates vs alpha-beta, tuning MCTS for tactical sharpness is hard;
  GPL-3.0.
- **Reusable**: 1858 move encoding (used by our dataset, S11); history planes; PUCT with FPU and Dirichlet noise at
  root; the policy/value two-head network.

### AlphaZero (S12, cited) — DeepMind, 2017
- Public description: tabula-rasa self-play RL; MCTS guided by policy and value heads; 4672-move policy space.
- **Status**: canonical reference for self-play training; not re-fetched.

## 3. Human-move prediction models

### Maia / Maia-2 (S04, S05)
- Maia-2 README: "unified, skill-aware chess model for predicting human moves and outcomes across Elo levels"
  (NeurIPS 2024, arXiv:2409.20553); supports CUDA/MPS/CPU; Maia-3 (arXiv:2605.19091) and Maia4All adapt to individual
  players from few games.
- **Distinction**: Maia predicts *human* moves at a given skill level; this is not the same objective as selecting the
  objectively strongest move. NovaZero must keep two separate objectives/heads and measure them separately.
- **Reusable**: skill/Elo conditioning, per-player adaptation, human-move targets for the style head.

## 4. Closed engines
- **Komodo (S15)**: proprietary; internal implementation unavailable. Public strength is high in classical ratings,
  but no technical claim is made here. **Stockfish-based Komodo Dragon** is closed; no source inspected.
- **AlphaChess / AlphaZero derivatives**: no single canonical open implementation inspected; the architecture is the
  S12 family.

## 5. Historical engines
- **Crafty (S14)**: classic C alpha-beta engine by Robert Hyatt; still a readable reference for PVS/TT/history
  heuristics, but not code-inspected here. Status: `discovered`.

## Cross-engine observations (facts)

1. Top open-source classical engines converge on alpha-beta/PVS + NNUE with incremental accumulators, TT, LMR,
   history/correction history and pruning (S01, S06-S09).
2. Top neural engine uses MCTS/PUCT with 112-plane history inputs and a 1858-move policy (S02).
3. Position-type adaptive behaviour is already attempted in a Stockfish derivative (ShashChess, S10) — an existing
   precedent for NovaZero's adaptive style objective.
4. Human-move modelling exists as a separate line (Maia, S04) with Elo conditioning.

## Gaps in this survey
- No source-code inspection of Crafty, Komodo, or the lc0 training client.
- No benchmark numbers were reproduced from these engines in this phase; any rating figures quoted in their
  READMEs are third-party numbers, not NovaZero measurements.
