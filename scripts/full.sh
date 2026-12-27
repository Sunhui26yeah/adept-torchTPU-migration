#!/bin/bash
# Full ADePT RTE run (SELECTION.md command, seed 42), identical on GPU and TPU.
# Usage: full.sh <out_dir> [extra args]   (run from the code directory with the python env active)
# Runs train.py through scripts/run_logged.py (measurement-only: timestamped LOGJSON lines); ADEPT_ENTRY=train.py runs it directly.
# Only measurement settings are added: --logging_steps 100 (default 500) for a denser loss curve, --report_to none.
OUT=$1; shift
python3 ${ADEPT_ENTRY:-scripts/run_logged.py} \
  --peft_type PROMPT_TUNING_LORAX --lora_embedding_lr 1e-4 --learning_rate 3e-1 \
  --prefix_length 60 --r 19 --task_name rte --dataset_config_name en \
  --model_name_or_path t5-base --do_train --do_eval --do_predict \
  --per_device_train_batch_size 32 --per_device_eval_batch_size 32 --max_seq_length 256 \
  --save_strategy steps --evaluation_strategy steps --max_steps 30000 --eval_steps 1000 --save_steps 1000 \
  --warmup_steps 500 --weight_decay 1e-2 --load_best_model_at_end --gradient_accumulation_steps 1 \
  --save_total_limit 1 --seed 42 --logging_steps 100 --report_to none \
  --output_dir $OUT "$@"
