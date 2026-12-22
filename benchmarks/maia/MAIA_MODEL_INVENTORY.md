# Maia Model Inventory

Maia is used by NovaZero **only as an external benchmark opponent**. No Maia
game, move, weight or output enters any NovaZero training artifact.

## Source

- Project: https://github.com/CSSLab/maia-chess (Maia Chess, Cornell CSSLab)
- Models: release `v1.0` assets —
  https://github.com/CSSLab/maia-chess/releases/tag/v1.0
- Paper: McIlroy-Young et al., "Detecting Individual Decision-Making Style:
  Exploring Behavioral Stylometry in Chess" (NeurIPS 2020). The classic Maia
  models are Leela-Zero-style policy+value networks; their released weights
  run under **lc0**.

## Verification of correct usage

Research findings (protocol chosen from these sources):

1. The Maia project's own instructions ("How to Run Maia",
   github.com/CSSLab/maia-chess#how-to-run-maia) say the released
   `maia-<rating>.pb.gz` files are lc0 weight files, playable through lc0.
2. Maia's strength comes from its policy net trained on human games; the
   models are played **without MCTS search**. The project's own demo
   (maia-chess on Lichess, and the `maia-play`/giraffe tooling) uses the
   policy's top move. In lc0 terms: `go nodes 1` — one-node search, which
   makes lc0 output the raw best policy move. We verified lc0 v0.32.1 accepts
   `go nodes 1` and answers immediately with a `bestmove`.
3. lc0's `--weights` flag loads `.pb.gz` networks directly; Lc0 ≥ 0.31 is
   required for these files' backend format. We use the latest official lc0
   release (v0.32.1) built from the official source tree.
4. Deterministic, reproducible behaviour: lc0 options `Temperature=0`,
   `TempDecayMoves=0`, `TempEndgame=0`, `Threads=1` make move selection the
   argmax of the policy for every move.

No Stockfish configuration is used to stand in for Maia at any point.

## Files (local copies under `benchmarks/maia/weights/`)

SHA-256 of each local file; sizes match the release assets byte-for-byte:

| Model | File | Size (bytes) | SHA-256 |
|---|---|---|---|
| Maia 1100 | maia-1100.pb.gz | 1313193 | e1cf1cd0c96b8a4fa6a275f4b9fd54ed1ffebf9fe44641b9fceded310e9619c4 |
| Maia 1200 | maia-1200.pb.gz | 1249692 | ead4ba953f233ae732999ebc1e2b675378148527ebcfad2f0acbc5e4c224d98e |
| Maia 1300 | maia-1300.pb.gz | 1244431 | 36195f87bf4761834baa0bf87472b18509a7261a9d7d6f1a8443261369a733f2 |
| Maia 1400 | maia-1400.pb.gz | 1328977 | d5353ea6766356dad2d28920c6692f37a5f30963767f1a3105d33b4d0af011e8 |
| Maia 1500 | maia-1500.pb.gz | 1258199 | 35ab6f20421d59e1df3b17c5a5016947af4c6761368ef84044a9a9c7619a9a00 |

## Inference engine

- lc0 v0.32.1, built from https://github.com/LeelaChessZero/lc0 (tag v0.32.1)
  with the OpenBLAS CPU backend (no GPU in this workspace). Built by
  `tools/lc0/build_lc0.sh` from pinned upstream sources:
  - lc0 v0.32.1
  - protobuf v21.12
  - OpenBLAS v0.3.29
- `tools/lc0/lc0_version.txt` records the built binary's version banner.
- Per-move command: `go nodes 1` (policy inference only).

## NovaZero versions under benchmark

| Series | NovaZero build | Artifact / hash reference |
|---|---|---|
| phase1_classical | NovaZero1_GMStyle release binary | `release/NovaZero1_GMStyle/manifest.json` |
| phase5_official | NovaZero2_GMStyle release binary (current official) | `release/NovaZero2_GMStyle/manifest.json` |
| phase7_candidate | novazero.uci on `artifacts/phase7/models/union_h64_selwdl_draw05/model_export.npz` | sha256 of that file recorded in `MAIA_EXECUTION_METADATA.json` |

Checkpoint hashes are recorded at run time in
`benchmarks/maia/results/MAIA_EXECUTION_METADATA.json`.
