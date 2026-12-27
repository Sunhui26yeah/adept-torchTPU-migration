#!/bin/bash
# Full TPU run (scripts/full.sh, seed 42) with the same instrumentation as the smoke: HLO dump + count every 60 s (L2(b)),
# tpu-info every 60 s (L4 duty cycle / HBM), L2 device/audit/profiler checks at steps 1500-1513 (ADEPT_L2_STEP).
# Usage: nohup bash scripts/tpu/tpu_full.sh <out_dir> &
OUT=$1
mkdir -p $OUT
export XLA_FLAGS="--xla_dump_hlo_as_text --xla_dump_to=$OUT/hlo"
export ADEPT_L2_STEP=${ADEPT_L2_STEP:-1500}
( while true; do echo "$(date +%s) $(ls $OUT/hlo 2>/dev/null | grep -c after_optimizations.txt)"; sleep 60; done ) > $OUT/hlo_count.log 2>&1 &
HLO_PID=$!
( while true; do echo "=== $(date -u +%FT%TZ)"; tpu-info 2>&1 | grep -A3 -i "duty\|hbm\|memory usage" | head -20; sleep 60; done ) > $OUT/tpu_info.log 2>&1 &
INFO_PID=$!
echo "FULL_START $(date -u +%FT%TZ)"
s=$(date +%s)
bash scripts/full.sh $OUT/run > $OUT/full.log 2>&1
rc=$?
echo "EXIT $rc WALL $(( $(date +%s)-s ))" | tee -a $OUT/full.log
echo "FULL_END $(date -u +%FT%TZ)"
kill $INFO_PID $HLO_PID 2>/dev/null
exit $rc
