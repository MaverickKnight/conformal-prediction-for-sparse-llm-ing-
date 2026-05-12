import json
import os
import sys
import argparse
import pickle
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
LLM_PRUNER_ROOT = os.path.abspath(os.path.join(ROOT, "..", "sparse", "LLM-Pruner"))
if LLM_PRUNER_ROOT not in sys.path:
    sys.path.insert(0, LLM_PRUNER_ROOT)

from LLMPruner.peft import PeftModel  # noqa: E402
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


def load_pruned_model(args):
    # Pre-load dynamic modules for trust_remote_code models (e.g. Falcon)
    if getattr(args, "base_model", None) and os.path.isdir(args.base_model):
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
            _cfg = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)
            AutoModelForCausalLM.from_config(_cfg, trust_remote_code=True)
            del _cfg
        except Exception:
            pass

    # Monkey-patch ModuleList to tolerate missing attributes from older/newer torch versions
    _orig_getattr = torch.nn.ModuleList.__getattr__
    def _safe_getattr(self, name):
        try:
            return _orig_getattr(self, name)
        except AttributeError:
            if name == '_forward_unimplemented':
                return None
            raise
    torch.nn.ModuleList.__getattr__ = _safe_getattr

    pruned_dict = torch.load(args.pruned_ckpt, map_location="cpu")

    # Restore original __getattr__
    torch.nn.ModuleList.__getattr__ = _orig_getattr

    tokenizer, model = pruned_dict["tokenizer"], pruned_dict["model"]

    if args.lora_ckpt:
        model = PeftModel.from_pretrained(model, args.lora_ckpt, torch_dtype=torch.float16)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = min(tokenizer.model_max_length, 2048)

    model.config.pad_token_id = tokenizer.pad_token_id = tokenizer.pad_token_id or 0
    model.config.bos_token_id = getattr(model.config, "bos_token_id", 1) or 1
    model.config.eos_token_id = getattr(model.config, "eos_token_id", 2) or 2

    if torch.cuda.is_available():
        model.half()
        # Check if model is too large for single GPU
        num_params = sum(p.numel() for p in model.parameters())
        model_size_gb = num_params * 2 / (1024**3)  # FP16 = 2 bytes per param
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if model_size_gb > gpu_mem_gb * 0.85:
            # Too large for single GPU — use device_map across GPUs
            from accelerate import dispatch_model, infer_auto_device_map
            max_mem = {}
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                max_mem[i] = f"{int(free * 0.85 / (1024**3))}GiB"
            max_mem["cpu"] = "64GiB"
            # Prevent splitting a single decoder layer across GPUs
            # (residual connection requires all sub-modules on same device)
            no_split = getattr(model.config, "_no_split_modules", None) or []
            if not no_split:
                # Auto-detect: use the class name of model.model.layers[0]
                try:
                    layer0 = model.base_model.model.model.layers[0]
                    no_split = [type(layer0).__name__]
                except (AttributeError, IndexError):
                    try:
                        layer0 = model.model.layers[0]
                        no_split = [type(layer0).__name__]
                    except (AttributeError, IndexError):
                        no_split = ["LlamaDecoderLayer"]
            device_map = infer_auto_device_map(
                model, max_memory=max_mem,
                no_split_module_classes=no_split,
            )
            model = dispatch_model(model, device_map=device_map)
            # Fix LoRA device mismatch: move each LoRA param to match
            # the device of its parent layer's base weight.
            for name, param in model.named_parameters():
                if "lora_" in name:
                    parts = name.split(".")
                    lora_idx = next(i for i, p in enumerate(parts) if p.startswith("lora_"))
                    base_path = ".".join(parts[:lora_idx])
                    try:
                        base_mod = model
                        for p in base_path.split("."):
                            base_mod = getattr(base_mod, p)
                        target_device = base_mod.weight.device
                        if param.device != target_device:
                            param.data = param.data.to(target_device)
                    except AttributeError:
                        pass
        else:
            model = model.cuda()
    model.eval()
    # --- 修复属性缺失的补丁 ---
    for attr in ["_output_attentions", "_use_sdpa", "_use_flash_attention_2"]:
        if not hasattr(model.config, attr):
            setattr(model.config, attr, False)
    
    # 确保主要的布尔开关也存在
    if not hasattr(model.config, "output_attentions"):
        model.config.output_attentions = False
    # -----------------------
    
    model.eval()
    return tokenizer, model


def get_model_outputs(model, tokenizer, data):
    all_outputs = []
    option_ids = [tokenizer.encode(opt)[-1] for opt in options]
    for exp in tqdm(data):
        inputs = prepare_inputs(tokenizer, exp)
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
    all_data_files = [args.file] if args.file != "xxx.json" else [
        "mmlu_10k.json", "cosmosqa_10k.json", "hellaswag_10k.json", "halu_dialogue.json", "halu_summarization.json"
    ]
    print(all_data_files)

    tokenizer, model = load_pruned_model(args)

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

        model_name = args.model_alias if args.model_alias else os.path.basename(args.pruned_ckpt.rstrip("/"))
        if model_name.endswith(".bin"):
            model_name = os.path.basename(os.path.dirname(args.pruned_ckpt)) or model_name[:-4]
        save_file = model_name + "_" + file.split(".json")[0] + "_" + args.prompt_method
        save_file += "_icl" + str(args.few_shot)
        if args.cot:
            save_file += "_cot"
        save_file += build_output_suffix(args.sample_size, len(prompt_data))

        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, save_file + ".pkl"), "wb") as f:
            pickle.dump(model_outputs, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pruned_ckpt", type=str, required=True)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--lora_ckpt", type=str, default=None)
    parser.add_argument("--model_alias", type=str, required=True)
    parser.add_argument("--data_path", type=str, default="data")
    parser.add_argument("--file", type=str, default="xxx.json")
    parser.add_argument("--prompt_method", type=str, default="base")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--few_shot", type=int, default=0)
    parser.add_argument("--cot", action="store_true", default=False)
    parser.add_argument("--sample_size", type=int, default=0)
    args = parser.parse_args()
    main(args)

