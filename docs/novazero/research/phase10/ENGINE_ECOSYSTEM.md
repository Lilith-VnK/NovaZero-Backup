# Phase 10 — Engine ecosystem research

Date: 2026-12-19. Scope: public documentation and repository metadata reviewed in this
phase; no third-party engine code or weights were copied into NovaZero. Licensing is
recorded so any future code reuse follows the license.

| Project | Source | License | Core approach | Main lesson for NovaZero | Status |
|---|---|---|---|---|---|
| Stockfish | https://github.com/official-stockfish/Stockfish | GPL-3.0 | Alpha-beta PVS, TT, LMR/NMP/extensions, incremental NNUE (feature transformer + small MLP) | Sparse incremental NNUE plus strong hand-crafted search remains SOTA; hand-tuned search and quiet-search features matter more than raw network size | Reference; not integrated |
| nnue-pytorch | https://github.com/official-stockfish/nnue-pytorch | GPL-3.0 | PyTorch trainer/export for sparse HalfKP-family features, quantized CPU inference, sparse data loader | Trainer expects large binpack datasets (full recipe 800+ GB storage, >=16 GB RAM and >=8 GB VRAM); CPU-only NovaZero cannot match this scale | Reference; not integrated |
| Leela Chess Zero (lc0) | https://github.com/LeelaChessZero/lc0 | GPL-3.0 | PUCT/MCTS with policy+value neural guidance; transformer (BT4) research accepted as Chessformer at ICLR 2026 | Policy+value MCTS benefits from a learned policy; transformer needs GPU-scale self-play and large models | Lc0 build attempted in this workspace; blocked by network 403 (wrapdb) |
| AlphaZero | Silver et al., Science 2018 (public summary) | paper | Self-play policy+value with MCTS | Self-play targets scale with compute; no GPU here, so reuse existing supervised data first | Reference |
| Maia / Maia-2 | https://github.com/CSSLab/maia2 ; arXiv:2409.20553 | code per repo (see LICENSE) | Skill-conditioned human move prediction; Maia-2 uses skill-aware attention across rating levels | Human style is a separate, skill-conditioned model; evaluate style independently of engine strength | Reference for Objective B only |
| Ethereal | https://github.com/AndyGrant/Ethereal | GPL-3.0 | Classical alpha-beta + NNUE | Compact, readable search reference | Reference |
| Berserk | https://github.com/jhonnold/berserk | GPL-3.0 | Alpha-beta + NNUE | Clean search/NNUE integration patterns | Reference |
| PlentyChess | https://github.com/Yoshie2000/PlentyChess | GPL-3.0 | Alpha-beta + efficient NNUE | Modern feature/quantization trade-offs | Reference |
| RubiChess | https://github.com/Matthies/RubiChess | GPL-3.0 | Alpha-beta + NNUE | Engineering polish; parameter tuning | Reference |
| ShashChess | https://github.com/amchess/ShashChess | GPL-3.0 | Stockfish derivative exploring evaluation/experts | Material/phase expert ideas (Consilium-style) informed Phase 9; NovaZero evidence does not support them yet | Reference; Phase 9 result negative |
| Komodo | commercial/public info | proprietary | Classical + NNUE | Commercial tuning discipline; no code reuse | Reference only |
| Crafty | https://github.com/.../crafty (public historical engine) | per repo | Classical alpha-beta | Historical baseline; not competitive in 2026 | Reference only |

## Local NovaZero facts driving Phase 10

- NovaZero's native engine already uses a Stockfish-style structure: PVS alpha-beta with
  iterative deepening, transposition table, killers/history, quiescence, LMR and an
  incremental HalfKP+PSQT NNUE accumulator in C++17 (`native/`), plus a Python UCI wrapper.
- Phase 9 ablations at 100 ms/move (64 matched games vs the gate model):
  neural evaluation removal −237.5 ± 68.6 Elo; LMR removal −77.2 ± 67.9; policy ordering
  removal `with_policy` +38.2 ± 63.0; check extension −10.9 ± 62.0; unconditioned
  `head_off` +106.3 ± 75.0. Neural evaluation and LMR are the two largest measured
  contributors in NovaZero.
- Stockfish/nnue-pytorch's data and hardware requirements (see fetched README) explain why
  Phase 9's 600-step CPU models underfit compared with production engines; they do not
  justify adding parameters without data.
- Local Stockfish source is present under `tools/stockfish/stockfish/` for a future
  reference-strength match; Lc0 build is blocked on wrapdb network 403, so Maia via Lc0
  remains unavailable in this workspace.

## Adoption guidance

1. Keep the sparse incremental NNUE backbone and native alpha-beta search for Objective A.
2. Borrow concepts (incremental update, quantized int8/int16 inference, PVS/TT discipline,
   quiet/search improvements) rather than copy GPL code.
3. Use Stockfish as an external strength reference only after a proper local build; never
   train on engine outputs without licensing/provenance review.
4. For Objective B, use Maia-2-style skill-aware modeling ideas as research guidance; Maia
   remains an evaluation reference and must not become a NovaZero trainer or teacher.
