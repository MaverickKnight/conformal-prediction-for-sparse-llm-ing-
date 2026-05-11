#!/bin/bash
set -e          # 出错即停止
set -x          # 打印每条命令（调试用）
cd /workspace/ub-lowsample
export CUDA_VISIBLE_DEVICES=0,1

MODEL_PATH=/workspace/ip/sweight/Llama-2-7b-hf_magnitude_s0.5
MODEL_NAME=Llama-2-7b-hf_magnitude_s0.5

for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /workspace/ip/mlogit \
      --sample_size 2000
  done
done

MODEL_PATH=/workspace/ip/sweight/Llama-2-13b-hf_magnitude_s0.5
MODEL_NAME=Llama-2-13b-hf_magnitude_s0.5

for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /workspace/ip/mlogit \
      --sample_size 2000
  done
done