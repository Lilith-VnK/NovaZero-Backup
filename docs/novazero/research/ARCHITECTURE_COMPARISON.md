# Architecture Comparison

Comparison of architecture families against NovaZero's two objectives: (1) practical GM strength, (2) adaptive,
coherent human-like GM decisions. Sources: `SOURCE_REGISTRY.md`.

| Dimension | Classical alpha-beta + NNUE (Stockfish, S01) | MCTS/PUCT + NN (Lc0, S02) | Human-move model (Maia-2, S04) | Phase 1 NovaZero baseline |
|---|---|---|---|---|
| Search | PVS/negamax, depth-first, alpha-beta | best-first tree search, visit-count limited | none (policy argmax/sampling) | PVS negamax + quiescence, depth-limited |
| Evaluation | NNUE feature transformer + 2-3 dense layers | big residual conv/attention net (GPU) | transformer-like policy/value over board+history, Elo-conditioned | classical material+PST (baseline) vs NNUE-style sparse bag + MLP |
| Policy | move ordering heuristics only (MVV-LVA, killers, history) | 1858-way policy head guides PUCT | 1858-way human policy conditioned on Elo | 1858-way policy head (trained) as move ordering |
| Latency per eval | microseconds (incremental, SIMD) | milliseconds (GPU) | milliseconds (GPU) | microseconds (numpy sparse sum) |
| Hardware | CPU, multi-thread | GPU strongly preferred | GPU | CPU (4 cores here) |
| Strength ceiling | top of classical ratings | top overall at long TC | not built for peak strength | smoke scale only |
| Style/human-likeness | none | emergent, not controllable | explicit (Elo, player) | style head deferred to Phase 3 |
| Tactical sharpness | high at equal time | needs many visits | low | depends on depth |
| Data/training | self-play + engine evals | self-play RL | human games by rating band | Lc0-derived WDL+policy rows (S11) |

## What the evidence supports for NovaZero

1. **Search**: alpha-beta is the only family that reaches GM-level tactics on CPU hardware. Phase 1 baseline is
   alpha-beta; Phase 3 experiments will test whether PUCT/Gumbel hybrids or learned policy ordering add measurable
   value (ablation required).
2. **Evaluation**: NNUE-style sparse feature transformer + small MLP is the right first neural step: cheap enough for
   CPU search, proven shape (S01), and trainable in PyTorch (S03). Larger transformers/attention are deferred until a
   GPU training/eval loop exists.
3. **Policy**: the 1858-move Lc0 encoding aligns our labels (S11) with Lc0 (S02) and is also a natural candidate for a
   human-style head later (Maia also predicts per-move distributions, S04). Policy-trained models can reorder moves in
   alpha-beta immediately, which is a low-risk, measurable use.
4. **Human-like identity**: no existing engine combines peak alpha-beta strength with a *measured* adaptive style
   layer; ShashChess (S10) is the closest precedent and provides no ablation. NovaZero treats it as an open research
   question with a dedicated phase and metrics.

## Risk register

| Risk | Mitigation in plan |
|---|---|
| Python search too slow for meaningful Elo | relative-only claims at equal depth; native rewrite in Phase 2 |
| Data leakage inflates policy accuracy | group split by position cluster + leakage check (`prepare_data.py`) |
| Policy labels are Lc0 preferences, not human moves | separate "human-style" data and metrics in Phase 3; do not call Phase 1 policy "human-like" |
| Strength attributed to a component without ablation | baseline vs trained vs ablations in `evaluate.py` outputs |
| GPL code contamination | no code copied; encoding table provenance recorded |
