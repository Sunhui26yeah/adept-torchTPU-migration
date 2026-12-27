#!/bin/bash
# Smoke test of ADePT on RTE (SELECTION.md command) with caps only, identical on GPU and TPU.
# Usage: smoke.sh <out_dir> [extra args]   (run from the code directory with the python env active)
# Runs train.py through scripts/run_logged.py (measurement-only: timestamped LOGJSON lines); ADEPT_ENTRY=train.py runs it directly.
# Caps: 400 optimizer steps (instead of 30,000), loss logged every 10 steps, eval + checkpoint save at steps 200 and 400
# (full 138-example validation half), best-checkpoint reload at the end (load_best_model_at_end), then eval and
# predict on the full 139-example test half. Everything else (lr, warmup 500, schedule total = max_steps, seed 42) as in
# the full command. Note: train.py builds the linear schedule with num_training_steps = max_steps, as in the full run.
OUT=$1; shift
python3 ${ADEPT_ENTRY:-scripts/run_logged.py} \
  --peft_type PROMPT_TUNING_LORAX --lora_embedding_lr 1e-4 --learning_rate 3e-1 \
  --prefix_length 60 --r 19 --task_name rte --dataset_config_name en \
  --model_name_or_path t5-base --do_train --do_eval --do_predict \
  --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --max_seq_length 256 \
  --save_strategy steps --evaluation_strategy steps --max_steps 400 --eval_steps 200 --save_steps 200 \
  --warmup_steps 500 --weight_decay 1e-2 --load_best_model_at_end --gradient_accumulation_steps 1 \
  --save_total_limit 1 --seed 42 --logging_steps 10 --report_to none \
  --output_dir $OUT "$@"
