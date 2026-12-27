#!/bin/bash
# TPU smoke run with the L2 instrumentation. Usage: tpu_smoke.sh <out_dir> [debug]
#   - XLA_FLAGS dumps every compiled HLO module; hlo_count.log samples the number of *.after_optimizations.txt files
#     every 10 s (L2(b)); tpu_info.log samples duty cycle / HBM every 30 s.
#   - ADEPT_L2_STEP=150: device / dispatch-audit / profiler checks at steps 150-163 (L2(a)(c)); eval counts (L2(d)).
#   - With "debug": TORCH_TPU_ENABLE_DEBUG_CHECKS=1 and no HLO dump / L2 hooks (L2(e)).
OUT=$1; MODE=$2
mkdir -p $OUT
if [ "$MODE" = debug ]; then
  export TORCH_TPU_ENABLE_DEBUG_CHECKS=1
else
  export XLA_FLAGS="--xla_dump_hlo_as_text --xla_dump_to=$OUT/hlo"
  export ADEPT_L2_STEP=${ADEPT_L2_STEP:-150}
  ( while true; do echo "$(date +%s) $(ls $OUT/hlo 2>/dev/null | grep -c after_optimizations.txt)"; sleep 10; done ) > $OUT/hlo_count.log 2>&1 &
  HLO_PID=$!
fi
( while true; do echo "=== $(date -u +%FT%TZ)"; tpu-info 2>&1 | grep -A3 -i "duty\|hbm\|memory usage" | head -20; sleep 30; done ) > $OUT/tpu_info.log 2>&1 &
INFO_PID=$!
s=$(date +%s)
bash scripts/smoke.sh $OUT/run > $OUT/smoke.log 2>&1
rc=$?
echo "EXIT $rc WALL $(( $(date +%s)-s ))" | tee -a $OUT/smoke.log
kill $INFO_PID ${HLO_PID:-} 2>/dev/null
exit $rc
