"""
Generate logits using a SliceGPT-pruned model.

Usage:
    python generate_logit_slicegpt.py \
        --model meta-llama/Llama-2-7b-hf \
        --sliced_model_path ../TransformerCompression/sliced_models \
        --sparsity 0.25 \
        --data_path data \
        --prompt_method base \
        --output_dir outputs
"""
import sys
import os
import json
import argparse
import pickle
import torch
from tqdm import tqdm

# Add TransformerCompression to path so we can import slicegpt
TC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "TransformerCompression"))
if TC_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(TC_ROOT, "src"))

from slicegpt import hf_utils  # noqa: E402

# Reuse helpers from the original logit generation script
from generate_logit_slow_tk import (  # noqa: E402
    options,
    load_data,
    get_fewshot_exps,
    format_base_prompt,
    format_shared_prompt,
    format_task_prompt,
    prepare_inputs,
)
from sample_selection import build_output_suffix, get_demo_ids_from_source, select_eval_data  # noqa: E402


def load_sliced_model(args):
    """Load a SliceGPT-pruned model using the slicegpt library."""
    model_adapter, tokenizer = hf_utils.load_sliced_model(
        args.model,
        args.sliced_model_path,
        sparsity=args.sparsity,
        round_interval=args.round_interval,
        token=args.hf_token,
    )

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = min(tokenizer.model_max_length, 2048)

    model = model_adapter.model
    model.half()

    if torch.cuda.is_available():
        num_params = sum(p.numel() for p in model.parameters())
        model_size_gb = num_params * 2 / (1024**3)
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        num_gpus = torch.cuda.device_count()

        if model_size_gb > gpu_mem_gb * 0.85 and num_gpus > 1:
            # Use SliceGPT's own distribute_model which respects no_split_module_classes
            from slicegpt import gpu_utils
            gpu_utils.distribute_model(model_adapter)
            print(f"Model distributed across {num_gpus} GPUs (model size: {model_size_gb:.1f} GiB)")
        else:
            model.to("cuda")

    model.eval()
    return tokenizer, model


def get_model_outputs(model, tokenizer, data):
    all_outputs = []
    option_ids = [tokenizer.encode(opt)[-1] for opt in options]
    # Determine the device of the model's first parameter (handles multi-GPU dispatch)
    device = next(model.parameters()).device
    for exp in tqdm(data):
        inputs = tokenizer(exp["prompt"], return_tensors="pt", truncation=True)
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        logits_full = outputs.logits.detach()[:, -1, :].squeeze(0)
        logits_options = logits_full[option_ids]
        all_outputs.append({
            "id": exp["id"],
            "logits_options": logits_options.float().cpu().numpy(),
        })
    return all_outputs


def main(args):
    if args.file != "xxx.json":
        all_data_files = [args.file]
    else:
        all_data_files = [
            "mmlu_10k.json", "cosmosqa_10k.json", "hellaswag_10k.json",
            "halu_dialogue.json", "halu_summarization.json",
        ]
    print(all_data_files)

    tokenizer, model = load_sliced_model(args)

    for file in all_data_files:
        data = load_data(os.path.join(args.data_path, file))
        demo_ids = get_demo_ids_from_source(data[0]["source"], args.few_shot)
        fewshot_exps = get_fewshot_exps(data, demo_ids) if args.few_shot > 0 else None
        eval_data = select_eval_data(data, args.sample_size, demo_ids)

        prompt_data = []
        for datum in eval_data:
            if args.prompt_method == "base":
                prompt_data.append(format_base_prompt(datum, args, fewshot_exps=fewshot_exps))
            elif args.prompt_method == "shared":
                prompt_data.append(format_shared_prompt(datum, args, fewshot_exps=fewshot_exps))
            elif args.prompt_method == "task":
                prompt_data.append(format_task_prompt(datum, args, fewshot_exps=fewshot_exps))
            else:
                raise NotImplementedError("Not supported prompt method.")

        print(f"There are {len(prompt_data)} evaluation data in {file}.")
        model_outputs = get_model_outputs(model, tokenizer, prompt_data)

        model_name = os.path.basename(args.model.rstrip("/"))
        save_file = f"{model_name}_sliced{args.sparsity}_{file.split('.json')[0]}_{args.prompt_method}"
        save_file += f"_icl{args.few_shot}"
        if args.cot:
            save_file += "_cot"
        save_file += build_output_suffix(args.sample_size, len(prompt_data))

        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, save_file + ".pkl"), "wb") as f:
            pickle.dump(model_outputs, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Original model name/path (e.g. meta-llama/Llama-2-7b-hf)")
    parser.add_argument("--sliced_model_path", type=str, required=True, help="Path to the sliced model directory")
    parser.add_argument("--sparsity", type=float, required=True, help="Sparsity used during slicing")
    parser.add_argument("--round_interval", type=int, default=8)
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--data_path", type=str, default="data")
    parser.add_argument("--file", type=str, default="xxx.json")
    parser.add_argument("--prompt_method", type=str, default="base")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--cot", action="store_true", default=False)
    parser.add_argument("--sample_size", type=int, default=0)
    args = parser.parse_args()
    main(args)

