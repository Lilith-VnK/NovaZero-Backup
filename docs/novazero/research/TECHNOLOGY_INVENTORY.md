# Technology Inventory

Status values: `discovered`, `understood`, `prototyped`, `benchmarked`, `experimentally_validated`, `rejected`, `deferred`.
Only technologies exercised by a real run in this repository are marked `benchmarked`/`experimentally_validated`;
being used by a strong engine is **not** validation (see directive section 3). Sources: `SOURCE_REGISTRY.md`.

## A. Neural architectures and representations

| Technology | Category | Origin / used by | Principle | Strengths | Weaknesses | Cost / memory | Impl. complexity | Py/C++/Rust | GPU | Suitability | Hybrid combos | Status | Sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NNUE sparse feature transformer + small MLP | neural eval | Stockfish, Ethereal, RubiChess, PlentyChess | sum of embedding rows for active piece-square features, clipped ReLU, 2 dense layers to 1 scalar | CPU-microsecond eval, incremental update, strong positional play | feature engineering needed; limited long-horizon abstraction | O(features) per update; 40k x H params | medium | all | no | high | policy/value heads share trunk; threat inputs | `benchmarked` at smoke scale (policy head beats uniform on frozen test; WDL not above prior; loses to classical eval at depth 2 - see DDR-5); `understood` from S01 | S01, S06, S08, S09 |
| Half-king (HalfKP-style) input features | representation | Stockfish family | condition piece features on king square | captures king safety/position context | 64x640 feature space | 40960 rows | low | all | no | high | with threat/pair feature sets | `prototyped` | S01 |
| Threat / pair feature inputs | representation | Stockfish, PlentyChess | add attacked/defended piece pairs as features | tactical/positional gain (claimed by authors) | bigger input dims, more data needed | higher accumulator | medium | all | no | medium | add to NNUE feature set | `discovered` | S01, S08 |
| Residual CNN (Lc0 nets) | neural eval+policy | Lc0 | conv residual blocks over 112 planes | strong strategy, no feature engineering | GPU needed; ms per eval | 10^6-10^8 params | high | C++/CUDA, PyTorch | yes | medium (Phase 3) | policy guide for MCTS or alpha-beta | `discovered` | S02 |
| Transformer / ViT / attention | neural policy | research (S13 hypothesis), Maia-2 style models | self-attention over board/history tokens | long-range interactions, scalable | data/compute hungry; slow per node | large | high | PyTorch/JAX | yes | medium for style policy | action-value head without search | `discovered` | S04, S13 |
| Mixture of Experts | architecture | general ML | route to specialist subnetworks | capacity without linear compute | routing instability, complexity | moderate-high | medium | PyTorch | maybe | test as style/position-type heads | shared trunk + gated experts | `deferred` | — |
| Gated MLP (SwiGLU/GLU) | architecture | modern LLMs | gated linear units | slightly better per param | marginal for small MLP | low | low | all | no | low-medium | trunk ablation | `discovered` | — |
| Graph neural networks | architecture | research | message passing over piece interaction graph | relation modelling | slow, complex, unproven in chess engines | high | high | PyTorch | yes | low | tactical relation head | `deferred` | — |
| State-space / recurrent models | architecture | sequence modelling | compress history into state | long game-history context | unproven for chess eval | medium | high | PyTorch | maybe | low | history encoder | `deferred` | — |
| Embedding conditioning (Elo/style) | representation | Maia-2 | skill embedding modulates prediction | controllable style strength | needs per-skill data | tiny | low | all | no | high for style objective | style-conditioned policy head | `discovered` | S04 |
| 1858 Lc0 move encoding | policy representation | Lc0, S11 dataset | fixed table of all legal move strings | unique full policy space, matches dataset | sparse 1858 softmax, no sharing across squares | 1858 logits | low | all | no | high | factorized (from,to,promo) comparison | `prototyped` | S02, S11 |
| Factorized move policy (from/to/promotion) | policy representation | AlphaZero-style/chess LLM research | factorize move into from-square, to-square, promo heads | parameter sharing, smaller output | legality complications | low | medium | all | no | medium | hierarchical policy | `deferred` | S12 |
| Quantization (int8/int16 accumulators) | inference | Stockfish NNUE | integer dot products, clipped activations | 2-4x SIMD speed | small accuracy loss needs retrain/tuning | low | medium | C++/Rust | no | high for native Phase 2 | SIMD NNUE | `deferred` | S01 |

## B. Search technologies

| Technology | Category | Used by | Principle | Strengths | Weaknesses | Cost | Complexity | Suitability | Status | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| Alpha-beta negamax | search | classical engines | prune via bounds | exact with full window, CPU-friendly | needs ordering | low | low | high | `prototyped` | S01, S07 |
| PVS | search | Stockfish/Ethereal/Berserk | null-window re-search after first move | fewer nodes | ordering-sensitive | low | low | high | `prototyped` | S01, S07 |
| Iterative deepening | search | all alpha-beta engines | depth-by-depth with TT reuse | anytime; better ordering | python overhead | low | low | high | `prototyped` | S01 |
| Quiescence search | search | all | extend captures/checks at horizon | fixes horizon effect | can blow up in capture-rich positions | medium | low | high | `prototyped` | S07 |
| Transposition table | search | all | Zobrist-keyed cache of bounds | huge node savings | memory; repetition/50-move caveats | memory | medium | high | `prototyped` | S01, S07 |
| MVV-LVA + killers + history ordering | search | all | order likely-best first | tree-size reduction | tuning | low | low | high | `prototyped` | S07 |
| Null-move pruning | pruning | Stockfish/Berserk | pass turn to get cheap beta cutoff | large speedup in quiet positions | zugzwang errors | low | low | high | `deferred` (config flag exists) | S01, S07 |
| Late move reductions | pruning | Stockfish/Berserk | reduce depth of late quiet moves | major speedup | must re-search on fail-high | low | medium | high | `deferred` | S01, S07 |
| Futility / RFP / LMP | pruning | Stockfish/Berserk | skip hopeless moves at shallow depth | speedup | tactical risk | low | low | medium | `deferred` | S07 |
| ProbCut | pruning | Stockfish/Berserk | static-eval threshold to probe with reduced window | speedup | errors in tactical positions | medium | medium | medium | `deferred` | S01, S07 |
| Singular extensions | pruning/extension | Stockfish | extend uniquely good moves | tactical strength | cost | medium | high | medium | `deferred` | S01 |
| SEE (static exchange evaluation) | ordering/pruning | Stockfish/Berserk | material outcome of capture sequence | good capture ordering/pruning | approximate | low | medium | high | `deferred` | S07 |
| MCTS / PUCT | search | Lc0, AlphaZero | bandit tree search with policy prior | anytime, policy-driven, uncertainty-aware | tactical verification weak; GPU | high | high | medium (Phase 2/3) | `discovered` | S02, S12 |
| Dirichlet root noise | exploration | Lc0/AlphaZero | adds exploration priors at root | self-play diversity | hurts pure play if wrong eps/alpha | low | low | medium | `deferred` | S02 |
| FPU / virtual loss | MCTS tuning/parallel | Lc0 | unvisited-child value; parallel visit spreading | better search | tuning | low | low | medium | `deferred` | S02 |
| Policy-guided move ordering | learned search | NovaZero hypothesis | prior probabilities reorder alpha-beta moves | reduces nodes | inference cost | low | low | high | `rejected` at smoke scale (nodes +15%, DDR-5); revisit on stronger model | S02/S04 policy concept |
| Alpha-beta + PUCT hybrid | hybrid search | NovaZero hypothesis (H-S1) | PUCT over top-k policy candidates, alpha-beta verification | combine strategy + tactics | engineering complexity | medium-high | high | to test | `deferred` | — |
| Position-adaptive search allocation | adaptive | ShashChess position types (S10), hypothesis | switch algorithm/depth by position type or uncertainty | style + efficiency | risk of weakness; needs proof | medium | medium | to test | `deferred` | S10 |

## C. Evaluation technologies

| Technology | Used by | Principle | Status |
|---|---|---|---|
| Material + piece-square tables (PST) + mobility | classical engines | linear handcrafted score | `prototyped` (baseline) |
| WDL head (3-way softmax) | Lc0, AlphaZero, Maia | probability of win/draw/loss | `prototyped` |
| Soft WDL target cross-entropy | S11 WDL vectors | KL-like calibration loss | `prototyped` |
| Calibration (Brier, reliability bins) | evaluation practice | agreement of predicted probabilities with outcomes | `prototyped` |
| Uncertainty from WDL entropy | hypothesis | entropy as confidence proxy | `deferred` |
| Tablebase (Syzygy via Fathom) | Stockfish/Ethereal/PlentyChess | perfect 7-man endgame oracle | `discovered` (Phase 2) |
| Policy top-1 agreement | this project | fraction where model argmax = target argmax | `prototyped` |

## D. Training technologies

| Technology | Principle | Status | Sources |
|---|---|---|---|
| Supervised distillation from engine WDL+policy (S11) | imitate strong distribution | `prototyped` | S11 |
| Multi-task WDL + policy loss | shared trunk regularisation | `prototyped` | — |
| Mirror augmentation (colour swap + flips) | symmetry data doubling | `prototyped` | S11 note |
| Self-play RL (AlphaZero loop) | improve from own games | `deferred` | S12, S02 |
| Self-distillation from own search | generate data from current engine | `deferred` | S08 |
| Human-move imitation / Elo conditioning | style objective | `deferred` | S04 |
| AWS/AdamW + cosine LR + AMP + grad clip | standard optimiser recipe | `prototyped` | — |
| Distributed data-parallel training | multi-GPU scaling | `deferred` | — |
| Population-based training / meta-learning | hyperparameter/agent search | `deferred` | — |

## E. Performance/compute technologies

| Technology | Principle | Status |
|---|---|---|
| Python + numpy sparse inference | row gather + matmul | `prototyped` |
| PyTorch training (CPU smoke; CUDA/bf16 on GPU) | autograd mini-batches | `prototyped` |
| C/C++/Rust native movegen + SIMD (AVX2/AVX-512/NEON) | bitboard + incremental NNUE | `deferred` (Phase 2) |
| Quantized int16 NNUE accumulators | SIMD-friendly dot products | `deferred` |
| Multi-threaded search (Lazy SMP) | shared TT parallel search | `deferred` |
| ONNX / TensorRT / custom CUDA kernels | GPU inference acceleration | `deferred` |
| Knowledge distillation / pruning | smaller student network | `deferred` |

## Matrix legend for language compatibility
- Py/C++/Rust column: whether an efficient implementation is straightforward in each. NNUE/search: all three
  (C/C++/Rust native, Python with numpy for prototyping). Large nets: PyTorch/CUDA first, C++ runtime later.

## Evidence policy
- A row marked `experimentally_validated` must cite a metrics file produced by a run in `artifacts/`. None are
  marked so at the end of Phase 1 except where the Phase 1 report explicitly records a measured comparison
  (classical vs NNUE eval, policy ordering ablation); those citations are added to `TECHNOLOGY_DECISION_RECORDS.md`
  after the runs complete.
