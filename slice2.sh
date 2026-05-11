export CUDA_VISIBLE_DEVICES="4,5"
MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-2-7b-hf_wanda_s0.1
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done


MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-2-7b-hf_wanda_s0.2
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-2-7b-hf_wanda_s0.3
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done


MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-2-7b-hf_wanda_s0.4
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-2-7b-hf_s0.5
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done


MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyy/models/meta-llama__Llama-2-7b-hf
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyy/models/meta-llama__Llama-3.1-8B
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-3.1-8B_s0.1
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done


MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-3.1-8B_s0.2
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-3.1-8B_s0.3
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done


MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-3.1-8B_s0.4
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done

MODEL_PATH=/mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_weight/meta-llama__Llama-3.1-8B_s0.5
for DATA in mmlu_10k.json cosmosqa_10k.json hellaswag_10k.json halu_dialogue.json halu_summarization.json; do
  for PROMPT in base shared task; do
    python generate_logit_slow_tk.py \
      --model "$MODEL_PATH" \
      --data_path data \
      --file "$DATA" \
      --prompt_method "$PROMPT" \
      --few_shot 1 \
      --output_dir /mnt/tidal-alsh01/usr/qinshengqian/research/c4/wyx/structed_sprase/if/wanda_logit \
      --sample_size 2000
  done
done
