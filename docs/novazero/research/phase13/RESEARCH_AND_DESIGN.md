# Phase 13 — Architecture Research and Design

## Research inputs

- Stockfish NNUE documentation (https://chessprogramming.org/Stockfish_NNUE,
  https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html):
  half-king-relative (HalfKP) feature sets feed a sparse incrementally updated accumulator
  on the side to move; production nets rely on large self-play/distilled datasets and
  integer quantisation.
- Phase 12 experience: a 1,536-row piece-square embedding table (H=256) trained on 407k
  Stockfish depth-10 labels reached val MAE 154.16 cp. The value net had no king-relative
  information.

## Feature design space tested (Stage 3-5)

All features use the side-to-move perspective and a single summed embedding followed by
`ReLU → Linear(H,32) → ReLU → Linear(32,1)`, exported as `NZ13HKP1` float32.

| mode | definition | table rows | result |
| --- | --- | ---: | --- |
| kb64 (exact HalfKP) | king square (64) × 12 piece slots × 64 squares × 2 perspectives | 98,304 | overfit on 407k rows: val MAE 172.35 (best epoch 1) |
| kb8 (8 king regions) | 8 mirrored king buckets × 12 × 64 × 2 | 12,288 | val MAE 160.4 (wd 2e-2); **0-48 match loss vs Phase 12** — sparse rows generalize poorly to search-reached positions (OOD Pearson 0.57 vs 0.82) |
| kb1 (= Phase 12) | 12 slots × 64 × 2 (no king context) | 1,536 | val MAE 154.5 with same code (matches Phase 12 baseline 154.16) |
| **hybrid** | 1,536 piece-square rows + 2×8×12 = 192 king-region × piece-type rows | **1,728** | **val MAE 147.94, Pearson 0.6256, sign acc 0.7136** at epoch 10 (H=128) |

Lessons:

1. Adding king-relative features as sparse interactions (64 or 8 king buckets multiplied
   by all piece-squares) hurts on 407k CPU-labelled rows: validation MAE looks acceptable
   but engine-reached positions are evaluated badly (diagnostic in
   `artifacts/phase13/ood_diagnostic.json`), and head-to-head play collapses.
2. Adding king context as a **low-cardinality additive feature group** (192 rows: king
   region × piece type) keeps every row densely trained and improves both MAE and
   Pearson. This is the Phase 13 architectural change carried forward.
3. Zero-initialised embeddings do not train through the first ReLU (all units dead);
   normal N(0, 0.02) initialisation is kept.

The engine `experimental/phase13/engine/` extends the Phase 12 incremental accumulator to
both perspectives and supports kb-N and hybrid tables from the `.nz13` header (`IN` size
selects the mode). King moves refresh the moving side's perspective; other moves apply
delta updates. Incremental and fresh evaluation agree exactly on castling test lines.

## Data expansion

The Phase 12 train split plus all other clean repository train pools (gm_broadcast_v4/v1/v2/v3,
data_gm_v1, human_dataset), minus every frozen val/test FEN, gives 328,245 new candidate FENs.
Together with the 406,464 Phase 12 train rows that survive the eval-FEN filter (987 rows that
overlapped `test_b4` and `gm_broadcast_v4` val are dropped), the final expanded pool has
**734,709 unique FENs**, labelled with Stockfish 19 depth 10 and sides-to-move oriented
(`build_expanded.py`, `artifacts/phase13/datasets/expanded_sf10/manifest.json`). Leakage
against all 11 frozen eval files is **0**. This near-doubles the training pool without
touching any held-out set.

## Final Phase 13 outcome (`exp_hyb_h128`)

Hybrid features with H=128 trained 12 epochs on the expanded pool reach val MAE **139.94 cp**,
Pearson **0.6627**, sign accuracy **0.7261**, test_v4 MAE **154.51 cp** (Phase 12: 183.28).
It beats Phase 12 44-4-0 at 6000 nodes and 44-4-0 at 12000 nodes, and beats the Phase 5
objective 44-4-0 at 6000 nodes and 47-1-0 at 100 ms. Ablations show that the expanded
dataset is the dominant driver: the dense kb1 H=256 model on the same data also beats Phase 12
48-0-0, and hybrid vs dense on equal data is -14.5 +/- 83.6 Elo at 6000 nodes (statistically
equal in play) while hybrid leads on every eval metric. Details in `PHASE13_REPORT.md`.
