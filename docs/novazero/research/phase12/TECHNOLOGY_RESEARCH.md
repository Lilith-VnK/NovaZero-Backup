# Phase 12 — Technology Research

*Sources retrieved during Phase 12 web search; claims marked "inference" are the author's
synthesis.*

## NNUE (Stockfish lineage)

- Stockfish's NNUE is a sparse, incrementally updated accumulator network evaluated on
  the side to move; only changed piece features are added/subtracted per move
  (chessprogramming.org/Stockfish_NNUE, official-stockfish.github.io/docs/nnue-pytorch-wiki).
- Production engines quantise accumulators and dot products to integers for fast CPU
  inference with SIMD; the Phase 12 engine keeps float32 but uses AVX2+FMA, which is
  fast enough at 768 features (~700k nps on 16-core host, single thread).
- Feature richness matters: HalfKAv2 and threat features outperform plain piece-square
  encodings. Phase 12 deliberately used 768 side-to-move piece-square features for a
  small reproducible baseline; its endgame and middlegame MAE show the limitation.

## Maia (human-like models, opponent/reference only)

- Maia is trained on human games to predict human moves via a CNN policy (and value)
  head without search (arxiv 2006.01855; Microsoft Research Maia technical deep dive).
- Maia-2 (arXiv 2409.20553) conditions on target rating bands; it is a human-move model,
  not a strength target. Phase 12 keeps Maia strictly as an external opponent
  (`benchmarks/maia/weights/maia-{1100,1500}.pb.gz` via `tools/lc0/lc0`) and as an
  evaluation reference, never as trainer or data source.
- Lesson for NovaZero GM-identity: policy imitation and objective strength must be
  measured separately; a pure value net can only express style through search move choice.

## Search (modern alpha-beta)

- Modern engine progression: transposition table + PVS + aspiration windows, then
  reverse futility pruning, null-move pruning, late move reductions, futility and
  late-move pruning, SEE-based move ordering, check extensions and quiescence
  (chessprogramming.org/Search_Progression; Stockfish `search.cpp`).
- `experimental/phase12/engine/search.hpp` implements this core stack. Depth reach at
  fixed nodes is the biggest source of the gain over the Python Phase 5 engine.

## MCTS and Gumbel AlphaZero

- Gumbel AlphaZero samples actions without replacement and uses sequential halving to
  improve policy under a fixed simulation budget (openreview bERaNdoegnO). *Inference:*
  it is a candidate for a future policy-head engine, but is not implemented in Phase 12,
  and without a GPU no self-play training loop is feasible here.

## Sources

- https://chessprogramming.org/Stockfish_NNUE
- https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html
- https://github.com/official-stockfish/nnue-pytorch
- https://arxiv.org/html/2006.01855
- https://arxiv.org/abs/2409.20553
- https://www.microsoft.com/en-us/research/project/project-maia/technical-deep-dive/
- https://chessprogramming.org/Search_Progression
- https://github.com/official-stockfish/stockfish/blob/master/src/search.cpp
- https://openreview.net/forum?id=bERaNdoegnO
