#!/usr/bin/env bash
# Phase 13 ablations: isolate hybrid features vs expanded data vs capacity, plus Maia 1300 reference for Phase 12.
set -u
cd "$(dirname "$0")/../../.."
CAND="./experimental/phase13/engine/nz13"
OPP12="./experimental/phase12/engine/nz12"
O12ENV="NZ12_EVALFILE=artifacts/phase12/models/main/nnue768_main.nz12"
B=artifacts/phase13/benchmarks
L=artifacts/phase13/logs
mkdir -p "$B" "$L"
run() {
  name="$1"; shift
  echo "=== $name start $(date -u +%H:%M:%S)"
  python3 -m experimental.phase12.tools.match "$@" --out "$B/$name.json" --pgn "$B/$name.pgn" > "$L/bench_$name.log" 2>&1
  echo "=== $name exit $? $(date -u +%H:%M:%S)"
}
run "abl_kb1exp_vs_nz12_nodes6000" --candidate-cmd "$CAND" --candidate-env "NZ13_EVALFILE=artifacts/phase13/models/exp_kb1_h256/nnue_hkp.nz13" --candidate-name "nz13_exp_kb1_h256" --opponent-cmd "$OPP12" --opponent-env "$O12ENV" --opponent-name nz12_main --tc nodes:6000 --games 48 --workers 10
run "abl_kb8exp_vs_nz12_nodes6000" --candidate-cmd "$CAND" --candidate-env "NZ13_EVALFILE=artifacts/phase13/models/exp_kb8_h128/nnue_hkp.nz13" --candidate-name "nz13_exp_kb8_h128" --opponent-cmd "$OPP12" --opponent-env "$O12ENV" --opponent-name nz12_main --tc nodes:6000 --games 48 --workers 10
run "abl_hyb_vs_kb1exp_nodes6000" --candidate-cmd "$CAND" --candidate-env "NZ13_EVALFILE=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13" --candidate-name "nz13_exp_hyb_h128" --opponent-cmd "$CAND" --opponent-env "NZ13_EVALFILE=artifacts/phase13/models/exp_kb1_h256/nnue_hkp.nz13" --opponent-name "nz13_exp_kb1_h256" --tc nodes:6000 --games 48 --workers 10
run "abl_hyb256_vs_hyb128_nodes6000" --candidate-cmd "$CAND" --candidate-env "NZ13_EVALFILE=artifacts/phase13/models/exp_hyb_h256/nnue_hkp.nz13" --candidate-name "nz13_exp_hyb_h256" --opponent-cmd "$CAND" --opponent-env "NZ13_EVALFILE=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13" --opponent-name "nz13_exp_hyb_h128" --tc nodes:6000 --games 48 --workers 10
run "abl_hyb128small_vs_hyb128exp_nodes6000" --candidate-cmd "$CAND" --candidate-env "NZ13_EVALFILE=artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13" --candidate-name "nz13_exp_hyb_h128" --opponent-cmd "$CAND" --opponent-env "NZ13_EVALFILE=artifacts/phase13/models/hyb_h128/nnue_hkp.nz13" --opponent-name "nz13_hyb_h128_407k" --tc nodes:6000 --games 48 --workers 10
echo "=== nz12_vs_maia1300 start $(date -u +%H:%M:%S)"
python3 -m experimental.phase12.tools.match --candidate-cmd "$OPP12" --candidate-env "$O12ENV" --candidate-name nz12_main --opponent-cmd "./tools/lc0/lc0 --weights=benchmarks/maia/weights/maia-1300.pb.gz" --opponent-name "Maia 1300" --tc movetime:100 --opponent-tc nodes:1 --games 24 --workers 6 --out "$B/nz12_vs_maia1300.json" --pgn "$B/nz12_vs_maia1300.pgn" > "$L/bench_nz12_vs_maia1300.log" 2>&1
echo "=== nz12_vs_maia1300 exit $? $(date -u +%H:%M:%S)"
echo "ALL_P13_ABL_DONE"
