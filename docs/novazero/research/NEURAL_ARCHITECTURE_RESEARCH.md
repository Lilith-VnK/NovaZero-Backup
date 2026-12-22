# Neural Architecture Research

Status tags: `understood` (mechanism explained and grounded), `deferred` (not needed for Phase 1),
`under_test` (Phase 1 implementation exists). Sources: `SOURCE_REGISTRY.md`.

## 1. Position representation

### Sparse binary feature sets (NNUE) — `under_test`
- A position is a set of active indices. A *feature transformer* maps each active index to a vector and sums them:
  `h = sum_{i in F(p)} W[i] + b`. This is exactly `torch.nn.EmbeddingBag(mode="sum")`.
- Stockfish concatenates several feature sets: PSQ, threats, pairs; `L1 = 1024`, `L2 = 32`, `L3 = 32` (S01).
- Cost: O(|F|) lookups; with an incremental accumulator only the changed features are updated between positions
  (S01, S08). This is why NNUE runs on CPU search at high node rates.
- For NovaZero Phase 1: "half-king" features — `(king_sq_of_side_to_move, piece_type, piece_sq)` over the canonical
  (side-to-move-relative) board: 64 x 640 = 40960 features, embedding dim configurable (smoke: 64, full: 256-1024).
- **Why mirrored/canonical input**: halves the feature space and makes black/white symmetric; the dataset rows are
  stored white-to-move (S11 README) and must be mirrored to produce black-to-move training samples.

### Dense board tensors (Lc0 style) — `understood`, `deferred`
- 112 binary planes = 8 history positions x (12 piece planes + 2 repetition + castling/en-passant/50-move planes)
  (`kInputPlanes = 112`, `kMoveHistory = 8`, S02).
- Requires convolution/residual blocks and GPU inference; not viable for CPU-speed per-node evaluation here.

### Move encoding — `under_test`
- Lc0 1858-move table (`kMoveStrs`, S02), confirmed against dataset S11 for:
  legal-set equality apart from castling (king-to-rook square `e1h1`/`e1a1`/`e8h8`/`e8a8`) and knight promotion
  (4-char string = promotion to knight, e.g. `c7c8`; `q`, `r`, `b` suffixed forms are the others).
- 1858 is compact and full (every legal move has a unique index). Alternatives (factorized from/to/promo heads)
  would shrink the output layer from 1858 to ~13x13x5 and are worth testing in Phase 3 once a stronger data scale exists.

## 2. Architecture families and suitability

| Architecture | Suitability for NovaZero | Where it fits | Status |
|---|---|---|---|
| MLP on sparse bag (NNUE) | high: CPU-fast, strong positional eval | WDL evaluation, move ordering | `under_test` |
| Residual CNN (Lc0 small) | medium: strong but GPU-bound | Phase 3 with GPU | `deferred` |
| Transformer / ViT / linear-attention | low for per-node eval at CPU; high for amortized policy (S13 hypothesis) | style policy, candidate ranking | `deferred` |
| Mixture of Experts | plausible: specialised heads per position type | adaptive style layer | `deferred` |
| Hierarchical / multi-head | high: WDL + policy + uncertainty + style share trunk | Phase 1 shares one trunk (WDL + policy) | `under_test` |
| Gated architectures (GLU/SwiGLU) | cheap alternative to ReLU MLP; test as ablation | trunk | `deferred` |
| Recurrent / SSM | possible for game-history context; no evidence of need yet | long-term planning | `deferred` |
| Graph neural networks | board as graph; research-level, expensive in Python | tactical relation modelling | `deferred` |
| Embedding-based (piece/position embeddings) | already the NNUE feature table; Elo embedding for style | style conditioning (Maia, S04) | `deferred` |
| Sparse networks / pruning / quantization | high: int8/int16 accumulators for SIMD | Phase 2 native inference | `deferred` |

## 3. Task fit (from the directive)

| Task | Best candidate from evidence | Notes |
|---|---|---|
| Position representation | sparse half-king features (S01 pattern) | cheap, incremental |
| Tactical recognition | search + quiescence; policy ordering; threat features (S08) | evaluation alone is not reliable tactically |
| Strategic planning | neural eval (NNUE or bigger net); history features in Lc0 | bigger net needed for long horizon |
| Policy prediction | 1858-way softmax head | trained on S11 legal-move distributions |
| WDL evaluation | 3-way softmax head | calibrated against S11 WDL targets |
| Search guidance | policy used for move ordering inside alpha-beta; PUCT in Phase 2/3 | measure nodes-to-depth gain |
| Human-like decision | Elo/style-conditioned policy head on human games (S04) | separate objective, separate metric |

## 4. Uncertainty and multiple heads
- A 3-class WDL softmax gives entropy; entropy can be an uncertainty proxy (high entropy = unclear position).
  This is an inference/hypothesis, not yet validated — planned for Phase 3 as a depth-allocation trigger.
- Multi-head design: shared trunk -> `wdl_head` (3), `policy_head` (1858), later `uncertainty_head`, `style_head`.
  Phase 1 trains WDL + policy jointly (multi-task loss with configurable weights).

## 5. Phase 1 model (decided)

```
features (40960) --EmbeddingBag(sum, dim H)--> ClippedReLU
   --> Linear(H, H2) -> ClippedReLU
       --> Linear(H2, 3)      (WDL logits)
       --> Linear(H2, 1858)   (policy logits; illegal moves masked)
```
- Exported to numpy: `emb` matrix (40960 x H), biases and dense weights; inference = sum of rows + 2 matmuls.
- Ablation in Phase 1: classical eval vs NNUE eval at equal search depth; WDL-only vs joint WDL+policy training for
  WDL loss; policy head used vs not used for move ordering (nodes-to-depth).

## Open questions (to test, not assumed)
- Does adding threat features (S08) measurably improve WDL loss at equal parameters? (Phase 2)
- Is factorized move policy better than 1858 softmax for unseen positions? (Phase 3)
- Does policy-guided ordering reduce nodes enough to justify inference cost in Python? (measured in Phase 1 eval)
