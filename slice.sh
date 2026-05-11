BASE_MODEL=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyy/models/meta-llama__Llama-3.1-8B
UQBENCH_DIR=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/ub-lowsample
OUT_ROOT=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight
LOGITS_DIR=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit
MODEL_TAG=meta-llama__Llama-3.1-8B_s0.1
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
export CUDA_VISIBLE_DEVICES="5,7"
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.1 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"


MODEL_TAG=meta-llama__Llama-3.1-8B_s0.2
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.2 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

MODEL_TAG=meta-llama__Llama-3.1-8B_s0.3
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.3 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

MODEL_TAG=meta-llama__Llama-3.1-8B_s0.4
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.4 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

MODEL_TAG=meta-llama__Llama-3.1-8B_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"

BASE_MODEL=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyy/models/meta-llama__Llama-2-7b-hf 
UQBENCH_DIR=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/ub-lowsample
OUT_ROOT=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight
LOGITS_DIR=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit
MODEL_TAG=meta-llama__Llama-2-7b-hf_s0.5
SAVE_DIR=$OUT_ROOT/$MODEL_TAG
python main.py \
  --model "$BASE_MODEL" \
  --prune_method wanda \
  --sparsity_ratio 0.5 \
  --sparsity_type unstructured \
  --save "$SAVE_DIR/eval_logs" \
  --save_model "$SAVE_DIR"


# MODEL_TAG=meta-llama__Llama-3.1-70B_s0.2
# SAVE_DIR=$OUT_ROOT/$MODEL_TAG
# python main.py \
#   --model "$BASE_MODEL" \
#   --prune_method wanda \
#   --sparsity_ratio 0.2 \
#   --sparsity_type unstructured \
#   --save "$SAVE_DIR/eval_logs" \
#   --save_model "$SAVE_DIR"

# MODEL_TAG=meta-llama__Llama-3.1-70B_s0.3
# SAVE_DIR=$OUT_ROOT/$MODEL_TAG
# python main.py \
#   --model "$BASE_MODEL" \
#   --prune_method wanda \
#   --sparsity_ratio 0.3 \
#   --sparsity_type unstructured \
#   --save "$SAVE_DIR/eval_logs" \
#   --save_model "$SAVE_DIR"

# MODEL_TAG=meta-llama__Llama-3.1-70B_s0.4
# SAVE_DIR=$OUT_ROOT/$MODEL_TAG
# python main.py \
#   --model "$BASE_MODEL" \
#   --prune_method wanda \
#   --sparsity_ratio 0.4 \
#   --sparsity_type unstructured \
#   --save "$SAVE_DIR/eval_logs" \
#   --save_model "$SAVE_DIR"