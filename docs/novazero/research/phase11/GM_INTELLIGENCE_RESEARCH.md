# Phase 11 Grandmaster intelligence research

## What human-like chess intelligence means here

Human-GM intelligence is a primary objective but must not be traded for objective
blunders. Phase 11 therefore builds a separate GM-identity evaluation framework
(`novazero/phase11_gm_eval.py`) on frozen GM test splits and reports objective
strength independently from human-style similarity.

Public human-modeling work supports this split. Maia was trained to predict
human moves rather than optimal moves, and its authors note that tree search
degrades pure human move matching; Maia-2 uses categorical skill-level embeddings,
skill-aware attention over board channels, auxiliary move labels (moved/captured
piece, origin, destination, check), and rapid-game data balancing. Those ideas
are useful for modeling human style, but they do not establish objective move
quality; Stockfish-style NNUE evaluation and search remain needed for strength.

References:

- Maia: https://arxiv.org/abs/2006.01855 (Aligning Superhuman AI with Human Behavior)
- Maia-2: https://arxiv.org/abs/2409.20553 (A Unified Model for Human-AI Alignment in Chess)

## Phase 11 framework and results

Test sets: frozen `artifacts/phase6/gm_broadcast_v3/test.npz` (7,774 positions)
and `artifacts/phase5/data_gm_v4/test.npz` (7,064 positions). Metrics:

1. Move agreement: top-1, top-3, top-5, MRR, policy CE, by opening/middlegame/
   endgame using ply and material thresholds.
2. Risk/profile: WDL expected score, draw probability, WDL CE/ECE, policy entropy,
   top-1 probability, phase top-1 gap.
3. Objective move quality: fixed depth-10 Stockfish oracle on a deterministic
   32-position frozen sample; mean/median/p90 centipawn loss vs best move, rates
   above 100/200 cp, capture-rate difference vs human top move. Stockfish is
   evaluation-only and never used for training.

Measured results on `gm_v3_test`:

| Model | Policy top-1 | Top-3 | MRR | Policy CE | WDL CE | Mean draw prob |
|---|---:|---:|---:|---:|---:|---:|
| Phase 5 official | 0.1648 | 0.3365 | 0.3101 | 2.986 | 1.3445 | 0.164 |
| gate_draw05 raw | 0.1638 | 0.3400 | 0.3100 | 2.972 | 1.2769 | 0.183 |
| T=0.5 | 0.1638 | 0.3400 | 0.3100 | 2.972 | 1.7286 | 0.110 |
| T=4.0 | 0.1638 | 0.3400 | 0.3100 | 2.972 | 1.1052 | 0.289 |
| Phase 11 cap32 | 0.1374 | 0.3047 | 0.2811 | 3.045 | 1.3194 | 0.151 |

Policy metrics are unchanged across T=0.5/1.0/4.0 because only WDL heads are
scaled; policy top-1 agreement is far below human top-move quality when used
without search. On the Stockfish depth-10 regret sample, human-top moves average
9.3 cp loss (0% over 100 cp), while objective policy-head argmax averages 414.8
cp (Phase 5), 684.0 cp (gate_draw05/T=0.5/T=4.0 share the same policy head), and
782.4 cp (cap32); 53-59% exceed 200 cp. This is an honest negative result for
treating policy argmax as a strong move selector. The hybrid engine's search
verification is essential.

## Behavioral/style measurements to add next

- Move-type profile: capture, check, castle, quiet, pawn-structure changes,
  sacrifice rate, and agreement with per-phase GM distributions.
- Risk profile under time pressure using explicit clock-aware logs.
- Per-GM style clustering / opening repertoire overlap after licensed GM data
  acquisition with verified titles and ratings.
- Agreement against Maia models when Lc0/Maia inference is available; Maia only
  as an opponent/evaluation reference, never as a training source.

## Conclusions

1. Separate Elo from GM-identity metrics; both are required in every candidate
   report.
2. Do not optimize top-1 move imitation alone: our policy argmax has poor
   objective regret, while human-top moves are near-optimal against a fixed oracle.
3. Improve GM-identity via richer human supervision and auxiliary labels while
   retaining objective search verification and a hard style margin.
