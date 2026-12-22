# Phase 12 — GM Playing Intelligence Research

Objective strength and human-like move choice are measured separately, as the Phase 12
directive requires.

## Metrics implemented (`experimental/phase12/tools/evaluate.py`)

- `human_top_move`: decode `pol_idx`/`pol_prob` of frozen GM test rows with
  `novazero.encoding.legal_policy_map` and measure its Stockfish depth-10 regret.
- `top1_human_agreement`: share of positions where the engine's searched move equals the
  human top move.
- `mean_cp_loss`: candidate move regret vs Stockfish depth-10 (objective quality).

## Results (candidate `main`, `go nodes 6000`)

| test set | n | candidate mean loss | candidate median | hit ≤50 cp | blunder >200 cp | human top mean loss | human median | top-1 agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gm_v3_test | 100 | 248.1 cp | 106.0 | 42% | 43% | 23.8 cp | 1.0 | 0.29 |
| gm_v4_test | 100 | 178.3 cp | 32.5 | 58% | 29% | 129.5 cp | 4.5 | 0.29 |

## Interpretation

- The candidate has **no policy head**; any human-likeness is a by-product of search over a
  value net. Top-1 agreement 0.29 is far below what a dedicated human-move policy network
  achieves (Maia models predict human moves directly; arxiv 2006.01855).
- Human top moves have low SF regret on `gm_v3_test` (23.8 cp mean) but much higher on
  `gm_v4_test` (129.5 cp mean), showing the frozen sets differ in how objectively sound
  the human move is — another reason not to conflate "human-like" with "strong".
- Endgame and tactical subsets (see `ARCHITECTURE_COMPARISON.md`) show the objective
  weakness directly: 27.8% blunder rate on the tactical subset and 18-23% on endgame
  subsets.

Next step for GM identity: a separate policy head trained on human moves with its own
held-out top-1/top-5 metrics, kept independent of the value head used for strength.
