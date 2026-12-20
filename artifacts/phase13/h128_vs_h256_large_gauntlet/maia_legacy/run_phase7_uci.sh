#!/bin/sh
# Wrapper for the phase7_candidate UCI engine because maia_bench.py prefixes the
# repo path to every non-absolute nova_command argument (so `-m novazero.uci`
# and option flags cannot be passed directly).
exec /vercel/sandbox/.venv/bin/python3 -m novazero.uci \
  --model /vercel/sandbox/repo/artifacts/phase7/models/union_h64_selwdl_draw05/model_export.npz \
  --second-model /vercel/sandbox/repo/release/NovaZero2_GMStyle/weights/nnue_secondary.npz \
  --style /vercel/sandbox/repo/release/NovaZero2_GMStyle/weights/style_head.npz \
  --name NovaZero-Phase7-union_h64_draw05
