#!/usr/bin/env bash
set -euo pipefail

# ========== 基本配置 ==========
model_name="tiiuae__falcon-7b"
ALL_GPUS="0,1"                          # 可用的所有 GPU，按需修改

BASE_MODEL="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyy/models/${model_name}"
PRUNE_DIR="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/weight/${model_name}_prune20"
RECOVER_DIR="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/recover/${model_name}_prune20_lora"
LOGIT_DIR="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/logit"
UB_ROOT="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/ub-lowsample"
PRUNER_ROOT="/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/LLM-Pruner"

MODEL_ALIAS="${model_name}_prune20_lora"
PRUNED_CKPT="${PRUNE_DIR}/pytorch_model.bin"

# HF 缓存
export HF_HOME=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/terminal/hf_cache
export HF_DATASETS_CACHE=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/terminal/hf_cache/datasets
export TRANSFORMERS_CACHE=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/terminal/hf_cache/hub

# 内网代理（沙盒环境访问外网必须）
export https_proxy=http://10.140.15.68:3128
export http_proxy=http://10.140.15.68:3128

# 减少 CUDA 显存碎片
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$PRUNE_DIR" "$RECOVER_DIR" "$LOGIT_DIR"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"

# # ---------- 自动计算 Stage 2 需要几张卡 ----------
# # 根据剪枝后 checkpoint 大小（≈FP16 模型体积）和单卡显存决定
# # 如果单卡放得下就用单卡（避免 DataParallel 跨设备错误），放不下才用多卡
# IFS=',' read -ra GPU_ARRAY <<< "$ALL_GPUS"
# NUM_ALL_GPUS=${#GPU_ARRAY[@]}
# FIRST_GPU="${GPU_ARRAY[0]}"

# # 取第一张卡的显存（GB），留 85% 给模型+优化器
# GPU_MEM_GB=$(python3 -c "
# import torch, os
# os.environ['CUDA_VISIBLE_DEVICES']='${FIRST_GPU}'
# mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
# print(f'{mem:.1f}')
# ")
# echo "Single GPU memory: ${GPU_MEM_GB} GB"

# # 估算模型大小：checkpoint 文件大小 ≈ FP16 权重，训练时需要约 4x（梯度+优化器状态）
# pick_gpus_for_training() {
#     local ckpt_path="$1"
#     python3 -c "
# import os, math
# ckpt_size_gb = os.path.getsize('${ckpt_path}') / (1024**3)
# # LoRA 训练大约需要 ckpt_size * 3（模型 + 梯度 + 优化器部分，LoRA 冻结大部分参数所以比全量小）
# train_mem_gb = ckpt_size_gb * 3
# gpu_mem = float('${GPU_MEM_GB}') * 0.85
# num_gpus_needed = max(1, math.ceil(train_mem_gb / gpu_mem))
# num_gpus_needed = min(num_gpus_needed, ${NUM_ALL_GPUS})
# print(num_gpus_needed)
# "
# }

# export CUDA_VISIBLE_DEVICES="$ALL_GPUS"
# echo "========== Stage 1: Taylor Pruning =========="
# cd "$PRUNER_ROOT"

# # 自动检测模型层数和是否使用 GQA，选择合适的剪枝脚本和参数
# # 优先用 AutoConfig（trust_remote_code），失败则直接读 config.json
# read -r NUM_LAYERS USE_GQA <<< "$(python3 -c "
# import json, os
# try:
#     from transformers import AutoConfig
#     cfg = AutoConfig.from_pretrained('${BASE_MODEL}', trust_remote_code=True)
#     nl = cfg.num_hidden_layers
#     nah = getattr(cfg, 'num_attention_heads', 0)
#     nkvh = getattr(cfg, 'num_key_value_heads', nah)
#     gqa = nkvh != nah
# except Exception:
#     # transformers 版本太老不认识 model_type，直接读 config.json
#     cfg_path = os.path.join('${BASE_MODEL}', 'config.json')
#     with open(cfg_path) as f:
#         d = json.load(f)
#     nl = d.get('num_hidden_layers', 32)
#     nah = d.get('num_attention_heads', 0)
#     nkvh = d.get('num_key_value_heads', nah)
#     gqa = nkvh != nah
# print(nl, int(gqa))
# ")"
# echo "Model layers: ${NUM_LAYERS}, GQA: ${USE_GQA}"

# # 剪枝范围：跳过前 4 层和最后 2 层
# BLOCK_START=4
# BLOCK_END=$((NUM_LAYERS - 2))

# # 自动检测 model_type，选择合适的剪枝脚本
# MODEL_TYPE="$(python3 -c "
# import json, os
# try:
#     from transformers import AutoConfig
#     cfg = AutoConfig.from_pretrained('${BASE_MODEL}', trust_remote_code=True)
#     print(getattr(cfg, 'model_type', 'unknown'))
# except Exception:
#     cfg_path = os.path.join('${BASE_MODEL}', 'config.json')
#     with open(cfg_path) as f:
#         d = json.load(f)
#     print(d.get('model_type', 'unknown'))
# ")"
# echo "Model type: ${MODEL_TYPE}"

# if [[ "$MODEL_TYPE" == qwen* ]]; then
#     # Qwen 系列（qwen2, qwen3 等）
#     PRUNE_SCRIPT="qwen.py"
#     EXTRA_ARGS=""
#     LORA_TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj"
# elif [[ "$MODEL_TYPE" == falcon* ]]; then
#     # Falcon 系列（falcon-7b 等）
#     PRUNE_SCRIPT="falcon.py"
#     EXTRA_ARGS=""
#     LORA_TARGETS="query_key_value,dense,dense_h_to_4h,dense_4h_to_h"
# elif [ "$USE_GQA" -eq 1 ]; then
#     # GQA 的 LLaMA 模型（如 70B）
#     PRUNE_SCRIPT="llama3.py"
#     EXTRA_ARGS=""
#     LORA_TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj"
# else
#     # 标准 LLaMA（7B/13B 等）
#     PRUNE_SCRIPT="hf_prune.py"
#     EXTRA_ARGS=""
#     LORA_TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj"
# fi

# # 大模型自动启用 device_map
# if [ "$NUM_LAYERS" -ge 60 ] || [ "$USE_GQA" -eq 1 ]; then
#     EXTRA_ARGS="${EXTRA_ARGS} --use_device_map"
# fi
# echo "Using ${PRUNE_SCRIPT}, block range: [${BLOCK_START}, ${BLOCK_END})"
# python "$PRUNE_SCRIPT" \
#   --base_model "$BASE_MODEL" \
#   --pruning_ratio 0.2 \
#   --block_wise \
#   --block_mlp_layer_start "$BLOCK_START" \
#   --block_mlp_layer_end "$BLOCK_END" \
#   --block_attention_layer_start "$BLOCK_START" \
#   --block_attention_layer_end "$BLOCK_END" \
#   --save_ckpt_log_name "$PRUNE_DIR" \
#   --save_model \
#   --device cuda \
#   --eval_device cuda \
#   --pruner_type taylor \
#   --taylor param_first \
#   --pruning_dataset wikitext2 \
#   --num_examples 10 \
#   --ppl_datasets "" \
#   $EXTRA_ARGS

# echo "========== Stage 2: LoRA Recovery =========="
# # 自动决定用几张卡：单卡放得下就单卡（避免 DataParallel 问题），放不下才多卡
# NEED_GPUS=$(pick_gpus_for_training "$PRUNED_CKPT")
# STAGE2_GPUS=$(IFS=','; echo "${GPU_ARRAY[*]:0:$NEED_GPUS}")
# echo "Model ckpt: $(du -h "$PRUNED_CKPT" | cut -f1), GPU mem: ${GPU_MEM_GB}GB -> using ${NEED_GPUS} GPU(s): ${STAGE2_GPUS}"
# export CUDA_VISIBLE_DEVICES="$STAGE2_GPUS"
# python post_training.py \
#   --prune_model "$PRUNED_CKPT" \
#   --base_model "$BASE_MODEL" \
#   --data_path yahma/alpaca-cleaned \
#   --output_dir "$RECOVER_DIR" \
#   --batch_size 16 \
#   --micro_batch_size 2 \
#   --num_epochs 2 \
#   --learning_rate 1e-4 \
#   --cutoff_len 256 \
#   --val_set_size 2000 \
#   --lora_r 8 \
#   --lora_alpha 16 \
#   --lora_dropout 0.05 \
#   --lora_target_modules "$LORA_TARGETS" \
#   --report_to none

echo "========== Stage 3: Generate Logits =========="
export CUDA_VISIBLE_DEVICES="$ALL_GPUS"
export PYTHONPATH="${PRUNER_ROOT}:${PYTHONPATH:-}"
cd "$UB_ROOT"

for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    echo "Running DATA=${DATA}, PROMPT=${PROMPT}"
    python generate_logit_slow_tk_pruned.py \
      --pruned_ckpt "$PRUNED_CKPT" \
      --base_model "$BASE_MODEL" \
      --lora_ckpt "$RECOVER_DIR" \
      --model_alias "$MODEL_ALIAS" \
      --data_path "$UB_ROOT/data" \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir "$LOGIT_DIR" \
      --sample_size 2000
  done
done

echo "========== Done =========="
echo "Pruned ckpt: $PRUNED_CKPT"
echo "LoRA adapter: $RECOVER_DIR"
echo "Logits dir: $LOGIT_DIR"