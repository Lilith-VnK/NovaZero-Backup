# NovaZero Source Registry

Accessed 2026-12-17. Status column: `verified` = fetched and inspected in this repository/task;
`cited` = referenced from inspected documentation or standard literature but not re-fetched.

| ID | Source | Type | Date / commit | License | Access | Used for |
|----|--------|------|---------------|---------|--------|----------|
| S01 | Stockfish — https://github.com/official-stockfish/Stockfish | C++ engine | commit `84eda064146c`, pushed 2026-12-13 | GPL-3.0 | verified (src/search.cpp, src/evaluate.cpp, src/nnue/nnue_architecture.h, src/nnue/nnue_feature_transformer.h) | NNUE shape, feature sets, search steps |
| S02 | Lc0 — https://github.com/LeelaChessZero/lc0 | C++ MCTS engine | commit `33195d50e90e`, 2026-12-10 | GPL-3.0 | verified (README.md, src/neural/encoder.h, encoder.cc, src/search/classic/search.cc) | 112 input planes, 1858 move encoding, PUCT/FPU/Dirichlet in search.cc |
| S03 | nnue-pytorch — https://github.com/official-stockfish/nnue-pytorch | trainer | commit `4582ecc6542b`, 2026-11-30 | GPL-3.0 | verified (metadata) | Stockfish NNUE training stack |
| S04 | Maia-2 — https://github.com/CSSLab/maia2 + arXiv:2409.20553 | human-move model | commit `f2a55e6d6169`, 2026-12-02; NeurIPS 2024 | repo license file | verified (README.md) | skill-aware human move prediction; Maia-3 pointer arXiv:2605.19091; Maia4All arXiv/OpenReview |
| S05 | Maia-1 — https://github.com/CSSLab/maia-chess | human-move model | commit `749204cf5979`, 2026-05-24 | repo license file | verified (metadata) | earlier Maia line |
| S06 | Ethereal — https://github.com/AndyGrant/Ethereal | C engine | commit `0e47e9b67f34`, 2024-06-11 | GPL-3.0 | verified (README.md) | alpha-beta + NNUE; moved commercial after NNUE; Syzygy/Fathom |
| S07 | Berserk — https://github.com/jhonnold/berserk | C engine | commit `3e3c96b742df`, 2026-12-10 | repo license | verified (README.md) | alpha-beta search feature list |
| S08 | PlentyChess — https://github.com/Yoshie2000/PlentyChess | C++ engine | commit `e0acc3975141`, 2026-12-13 | repo license | verified (README.md) | threat-input NNUE, 15B+ self-generated positions, bullet trainer, self-distillation |
| S09 | RubiChess — https://github.com/Matthies/RubiChess | C/C++ engine | commit `263f15d7960e`, 2026-11-03 | GPL-3.0 | verified (README.md) | handcrafted + NNUE (default since 2.0), AVX2/AVX-512/BMI2 builds |
| S10 | ShashChess — https://github.com/amchess/ShashChess | C++ Stockfish derivative | commit `2925cd69f3fd`, 2026-12-17 | GPL-3.0 | verified (README.md) | Shashin position-type algorithms, Leela+Stockfish eval collaboration, Q/S RL |
| S11 | ChessFENS dataset — https://huggingface.co/datasets/Maxlegrec/ChessFENS | Parquet dataset | revision `0d8d4e6bbda49d42e84c3272be026701659a457c` | see dataset card | verified (README.md, policy_index.py, dataset-00000.parquet) | WDL + 1858-policy training data |
| S12 | AlphaZero — arXiv:1712.01507 (Silver et al., 2017) | paper | 2017-12 | preprint | cited (not re-fetched; fetch tool unavailable) | MCTS + policy/value self-play baseline |
| S13 | Grandmaster-level chess without search — arXiv:2402.04494 (Ruoss et al., 2024) | paper | 2024-02 | preprint | cited (not re-fetched) | transformer amortized planning hypothesis |
| S14 | Crafty mirror — https://github.com/lazydroid/crafty-chess | classic C engine | mirror | see repo | verified (metadata only) | historical alpha-beta reference; not inspected in code |
| S15 | Komodo | commercial engine | — | proprietary | not available | no internal claims made; public strength figures only |
| S16 | chessprogramming.org | wiki | — | CC | cited (linked from S07/S09 READMEs) | definitions of search/eval techniques |
| S17 | Bullet NNUE trainer — https://github.com/jw1912/bullet | Rust trainer | cited in S08 | see repo | cited via S08 README | training library used by PlentyChess |

## Licensing notes

- Stockfish, lc0, nnue-pytorch, Ethereal, RubiChess, ShashChess are GPL-3.0 (S01, S02, S03, S06, S09, S10).
  Copyleft: code must not be copied into NovaZero unless NovaZero itself is GPL-compatible and attribution is kept.
  Phase 1 uses ideas and interfaces only (encoding definitions, algorithm descriptions), no copied source.
- Maia-2 license must be checked before reusing weights or code (S04).
- ChessFENS is used as training data only; its card should be re-checked for any usage restriction before redistribution.
- `policy_index.py` (1858 UCI-string ordering) is a factual move-list mapping from S11 / S02; if copied verbatim into
  NovaZero, record its provenance and license in the file header.

## Verification method

Sources S01, S02, S04, S06-S11 were fetched with `curl` from GitHub raw/API and Hugging Face endpoints; line-level
facts quoted in the documents are from those fetches. S12/S13/S15/S16/S17 were not fetched in this run and are cited
only at the level of their publicly known titles/roles. `pgnmentor.com` was requested through the network tool but
remained blocked by egress policy (HTTP 403 `X-Network-Policy: blocked`), so GM PGN collections were not used.
