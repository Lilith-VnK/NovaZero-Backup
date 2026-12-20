#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../../.."
mkdir -p artifacts/phase13/logs
L=artifacts/phase13/logs/train_expanded.log
: > "$L"
echo "=== exp_hyb_h128 start $(date -u +%H:%M:%S)" >> "$L"
python3 -m experimental.phase13.tools.train_hkp --train-split train_expanded --variants exp_hyb_h128 --king-buckets -1 --epochs 12 --lr 2e-3 --wd 1e-5 >> "$L" 2>&1
echo "=== exp_hyb_h128 exit $? $(date -u +%H:%M:%S)" >> "$L"
python3 -m experimental.phase13.tools.train_hkp --train-split train_expanded --variants exp_hyb_h256 --king-buckets -1 --epochs 12 --lr 2e-3 --wd 1e-5 >> "$L" 2>&1
echo "=== exp_hyb_h256 exit $? $(date -u +%H:%M:%S)" >> "$L"
python3 -m experimental.phase13.tools.train_hkp --train-split train_expanded --variants exp_kb1_h256 --king-buckets 1 --epochs 8 --lr 2e-3 --wd 1e-5 >> "$L" 2>&1
echo "=== exp_kb1_h256 exit $? $(date -u +%H:%M:%S)" >> "$L"
python3 -m experimental.phase13.tools.train_hkp --train-split train_expanded --variants exp_kb8_h128 --king-buckets 8 --epochs 10 --lr 1e-3 --wd 2e-2 >> "$L" 2>&1
echo "=== exp_kb8_h128 exit $? $(date -u +%H:%M:%S)" >> "$L"
echo EXP_TRAIN_DONE >> "$L"
