cd /workspace/sparse/wanda_llama2
export CUDA_VISIBLE_DEVICES=0,1
BASE_MODEL=/public_workspace/public/models/models--Qwen--Qwen3-8B
OUT_ROOT=/workspace/ip/sweight
LOGITS_DIR=/workspace/ip/diary
MODEL_TAG=Qwen3-8B_magnitude_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG


python main.py \
  --model "$BASE_MODEL" \
  --prune_method magnitude \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --seqlen 2048 \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"


BASE_MODEL=/public_workspace/public/models/models--Qwen--Qwen3-14B
OUT_ROOT=/workspace/ip/sweight
LOGITS_DIR=/workspace/ip/diary
MODEL_TAG=Qwen3-14B_magnitude_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG


python main.py \
  --model "$BASE_MODEL" \
  --prune_method magnitude \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --seqlen 2048 \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

BASE_MODEL=/public_workspace/public/models/Qwen3-32B
OUT_ROOT=/workspace/ip/sweight
LOGITS_DIR=/workspace/ip/diary
MODEL_TAG=Qwen3-32B_magnitude_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG


python main.py \
  --model "$BASE_MODEL" \
  --prune_method magnitude \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --seqlen 2048 \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

BASE_MODEL=/public_workspace/public/models/models--tiiuae--falcon-7b
OUT_ROOT=/workspace/ip/sweight
LOGITS_DIR=/workspace/ip/diary
MODEL_TAG=falcon-7b_magnitude_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG

python main.py \
  --model "$BASE_MODEL" \
  --prune_method magnitude \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --seqlen 2048 \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"
  