# NovaZero technology exploration update — Phase 8 (2026-12-18)

Scope: what changed in the wider chess-engine ecosystem since the Phase 1 survey
(`docs/novazero/research/ENGINE_ECOSYSTEM.md`, `NEURAL_ARCHITECTURE_RESEARCH.md`)
and what is worth testing in NovaZero. Sources are listed in `SOURCE_REGISTRY.md`
additions below and were retrieved on 2026-12-18.

## 1. What top open engines currently do

- **Training data drives strength more than architecture.** The Stockfish
  nnue-pytorch wiki is explicit that dataset quality/choice is empirical, that
  Lc0-derived (re-scored) data produces better playing nets than Stockfish-generated
  data alone, and that dataset *order* matters (Stockfish depth-9 / nodes-5000 data
  first, Lc0-derived data second). Engines also prune data sources by test games
  (NARC Genesys reports dropping two sources that measured -31 and -26.5 Elo).
- **Mixture-of-experts NNUE is now proven.** Triumviratus 8.0 ("Consilium",
  finished 2026-09-29) puts four expert weight sets on the HalfKAv2_hm input block,
  selected by material phase; the accumulator width and output layers stay
  unchanged. Reported gain: **+27.3 ± 8.3 Elo** over their previous release
  (15+0.15, 2000 games). This is the first released MoE input block shown to gain.
- **Architecture ideas have slowed** in the Stockfish line; gains come from data,
  SPSA-tuned network-dependent parameters, and search details rather than new net shapes.

## 2. Relevance to NovaZero

| Idea | NovaZero status | Worth adopting? |
|---|---|---|
| Phase-conditioned network capacity | Single H64 net, one weight set | Yes — material/phase bucketed experts or output buckets is the closest proven idea to our per-phase WDL weakness (endgame top-1 0.338 on gm_v3). |
| Data quality gates by test games | We keep sources by provenance/leakage only | Partially — our small benchmark budget (hundreds of games) cannot measure -25 Elo data effects; keep gates offline (CE/top-1) until budget grows. |
| Re-scored external data (Lc0-style) | Not used; we train on GM/union game outcomes | Candidate for Phase 9 at GPU scale: re-label union positions with a deeper fixed-node search. |
| SPSA tuning of eval parameters | Not used (fixed weights) | Deferred: needs many games; our CPU budget is the bottleneck. |
| WDL model + contempt/draw handling | draw05 weighting | Keep. |

## 3. Decision

1. Prototype a **2-expert phase-conditioned output head** (opening/ending) on the
   existing H64 trunk; evaluate on the frozen eval sets before any engine match.
2. Do not chase MoE input blocks yet: they need the GPU training budget to matter.
3. Keep the ablation-first methodology: every adopted idea must win a controlled
   match at 6000/12000 nodes before entering the candidate.

## 4. Sources

- official-stockfish/nnue-pytorch — README + Training datasets wiki:
  https://github.com/official-stockfish/nnue-pytorch
- Triumviratus NETWORKS.md (Consilium MoE, +27.3 ± 8.3 Elo):
  https://github.com/Tors3/Triumviratus/blob/main/docs/networks/NETWORKS.md
- Killer Chess Training — "Beyond Stockfish and Leela" (state of NNUE practice):
  https://forum.killerchesstraining.com/uploads/short-url/gnbboWwbS2BCOVY5ThbZxrlct1M.pdf
- NARC Genesys notes (data sources kept/dropped by test games):
  https://github.com/ (see NARC project page)
