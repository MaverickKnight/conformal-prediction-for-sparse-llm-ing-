import os
import gc
import sys
import time
import json
import copy
import random
import argparse
from typing import Tuple

import torch
import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import LLMPruner.torch_pruning as tp
from LLMPruner.pruner import hf_llama_pruner as llama_pruner
from LLMPruner.utils.logger import LoggerWithDepth
from LLMPruner.evaluator.ppl import PPLMetric
from LLMPruner.datasets.example_samples import get_examples
from LLMPruner.templates.prompts import prompts


def _get_rmsnorm_class(model):
    """Detect the RMSNorm class used by the model (LlamaRMSNorm, Qwen3RMSNorm, etc.)."""
    for module in model.modules():
        cls_name = type(module).__name__
        if "RMSNorm" in cls_name:
            return type(module)
    raise RuntimeError(
        "Cannot detect RMSNorm class in model. "
        "Make sure the model uses RMSNorm (LLaMA, Qwen3, etc.)."
    )


def _get_input_device(model):
    """Return the device of the model's embedding layer (first parameter).
    For device_map='auto' models, this is where inputs should be sent."""
    try:
        return next(model.model.embed_tokens.parameters()).device
    except (StopIteration, AttributeError):
        return next(model.parameters()).device

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
def main(args):
    set_random_seed(args.seed)

    logger = LoggerWithDepth(
        env_name="{}".format(args.save_ckpt_log_name), 
        config=args.__dict__,
        root_dir='prune_log',
        setup_sublogger=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        use_fast=True,
        trust_remote_code=True,
    )
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    elif getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.add_special_tokens({'pad_token': '<pad>'})

    config = AutoConfig.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )

    # For 70B+ models, use device_map="auto" for multi-GPU loading
    use_device_map = args.use_device_map or (
        hasattr(config, 'num_hidden_layers') and
        hasattr(config, 'hidden_size') and
        config.num_hidden_layers >= 60 and config.hidden_size >= 8000
    )

    if use_device_map:
        logger.log("Loading model with device_map='auto' for multi-GPU support")
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            config=config,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.float16 if args.device != "cpu" else None,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            config=config,
            trust_remote_code=True,
            low_cpu_mem_usage=True if args.torch_version >= 1.9 else False,
            torch_dtype=torch.float16 if args.device != "cpu" else None,
        )
        if args.device != "cpu":
            model.half()

    if args.test_before_train:
        logger.log("\n==================Generation Results before Pruning================\n")
        if not use_device_map:
            model = model.to(args.eval_device)
        input_dev = _get_input_device(model)
        model.eval()
        with torch.no_grad():
            for prompt in prompts:
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(input_dev)

                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )

                result = tokenizer.decode(generation_output[0])
                logger.log(result)

        eval_datasets = [d.strip() for d in args.ppl_datasets.split(',') if d.strip()]
        if eval_datasets:
            ppl = PPLMetric(model, tokenizer, eval_datasets, args.max_seq_len, device=input_dev)
            logger.log("PPL before pruning: {}".format(ppl))
        else:
            logger.log("Skip PPL evaluation before pruning because --ppl_datasets is empty.")

    if not use_device_map:
        model.to(args.device)

    # For large models, enable gradient checkpointing to reduce activation memory
    if use_device_map and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.log("Enabled gradient checkpointing to save memory during backward pass")

    # Detect the RMSNorm class dynamically
    RMSNormClass = _get_rmsnorm_class(model)
    logger.log("Detected RMSNorm class: {}".format(RMSNormClass.__name__))

    # Determine the device for input tensors
    input_dev = _get_input_device(model)

    pruner_type = args.pruner_type.lower()
    assert pruner_type in ['random', 'l2', 'l1', 'taylor']

    for param in model.parameters():
        param.requires_grad_(True)
    before_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    forward_prompts = tokenizer(
        ["Hello world", "The quick brown fox jumps over the lazy dog."],
        return_tensors="pt",
        padding=True,
    ).input_ids.to(input_dev)  # Only for building the dependency graph.

    if pruner_type == 'random':
        imp = tp.importance.RandomImportance()
    elif pruner_type == 'l1':
        imp = llama_pruner.MagnitudeImportance(p=1)
    elif pruner_type == 'l2':
        imp = llama_pruner.MagnitudeImportance(p=2)
    elif pruner_type == 'taylor':
        imp = llama_pruner.TaylorImportance(group_reduction=args.grouping_strategy, taylor=args.taylor)
    else:
        raise NotImplementedError

    logger.log("Use {} pruner...".format(pruner_type))

    # Detect MoE: if mlp has 'experts' attribute, it's a MoE model (e.g. Qwen3-30B-A3B)
    is_moe = hasattr(model.model.layers[0].mlp, 'experts')
    if is_moe:
        num_experts = len(model.model.layers[0].mlp.experts)
        logger.log("Detected MoE model with {} experts — skipping MLP pruning (MoE already sparse), only pruning attention".format(num_experts))

    if args.block_wise:
        # Build MLP root instances: for MoE, skip MLP (too many experts); for dense, use mlp.gate_proj
        if is_moe:
            mlp_roots = []  # skip MLP pruning for MoE
        else:
            mlp_roots = [model.model.layers[i].mlp.gate_proj
                         for i in range(args.block_mlp_layer_start, args.block_mlp_layer_end)]

        # For MoE, add router gate and all expert layers to ignored_layers
        # so the pruner doesn't accidentally modify them through dependency tracing
        ignored_layers = []
        if is_moe:
            for layer in model.model.layers:
                ignored_layers.append(layer.mlp.gate)  # router
                for expert in layer.mlp.experts:
                    ignored_layers.extend([expert.gate_proj, expert.up_proj, expert.down_proj])

        # For MoE with few KV heads, use o_proj as root (prunes from in_channels side)
        # so the pruner traces back to q/k/v_proj out_channels.
        # For dense Qwen, k_proj as root works fine.
        if is_moe:
            attn_roots = [model.model.layers[i].self_attn.o_proj
                          for i in range(args.block_attention_layer_start, args.block_attention_layer_end)]
            consec_groups = {}
            for layer in model.model.layers:
                consec_groups[layer.self_attn.q_proj] = layer.self_attn.head_dim
                consec_groups[layer.self_attn.k_proj] = layer.self_attn.head_dim
                consec_groups[layer.self_attn.v_proj] = layer.self_attn.head_dim
        else:
            attn_roots = [model.model.layers[i].self_attn.k_proj
                          for i in range(args.block_attention_layer_start, args.block_attention_layer_end)]
            consec_groups = {
                layer.self_attn.k_proj: layer.self_attn.head_dim for layer in model.model.layers
            }

        kwargs = {
            "importance": imp,
            "global_pruning": args.global_pruning,
            "iterative_steps": args.iterative_steps,
            "ch_sparsity": args.pruning_ratio,
            "ignored_layers": ignored_layers,
            "channel_groups": {
            },
            "consecutive_groups": consec_groups,
            "customized_pruners": {
                RMSNormClass: llama_pruner.hf_rmsnorm_pruner,
            },
            "root_module_types": None,
            "root_instances": attn_roots + mlp_roots
        }
        logger.log("Pruning Attention Layer = {}".format(list(range(args.block_attention_layer_start, args.block_attention_layer_end))))
        if is_moe:
            logger.log("MoE model: MLP pruning skipped (all expert layers ignored)")
        else:
            logger.log("Pruning MLP Layer = {}".format(list(range(args.block_mlp_layer_start, args.block_mlp_layer_end))))

        pruner = tp.pruner.MetaPruner(
            model,
            forward_prompts,
            **kwargs
        )
        model.zero_grad()

        logger.log("Start Pruning")
        for i in range(args.iterative_steps):

            if pruner_type in ['taylor']:
                example_prompts = get_examples(args.pruning_dataset, tokenizer, args.num_examples, seq_len = 64).to(input_dev)
                logger.log("Start Backwarding in iterative steps = {}...".format(i))
                if args.taylor in ['param_mix', 'param_second']:
                    for j in range(args.num_examples):
                        print(j)
                        batch_input = example_prompts[j].unsqueeze(0)
                        loss = model(batch_input, labels=batch_input).loss
                        logger.log("Loss = {}".format(loss))
                        loss.backward()

                        for module_param in model.parameters():
                            module_param.grad = module_param.grad * module_param.grad / args.num_examples
                            if hasattr(module_param, 'acc_grad'):
                                module_param.acc_grad += module_param.grad
                            else:
                                module_param.acc_grad = copy.deepcopy(module_param.grad)
                        model.zero_grad()
                        del loss.grad
                    
                # 逐条 forward + 梯度累积，避免大模型一次性 backward OOM
                for j in range(args.num_examples):
                    batch_input = example_prompts[j].unsqueeze(0)
                    loss = model(batch_input, labels=batch_input).loss / args.num_examples
                    loss.backward()
                logger.log("Loss (last sample, scaled) = {}".format(loss.item() * args.num_examples))
            # 2. 
            pruner.step()

            after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.log("After Iter {}/{}, #parameters: {}".format(i+1, args.iterative_steps, after_pruning_parameters))
        
            # modify inferece-related attributes
            for layer in model.model.layers:
                new_num_heads = layer.self_attn.q_proj.weight.data.shape[0] // layer.self_attn.head_dim
                new_num_kv_heads = layer.self_attn.k_proj.weight.data.shape[0] // layer.self_attn.head_dim
                # Dense Qwen stores num_heads on the module; MoE Qwen stores them in config
                if hasattr(layer.self_attn, 'num_heads'):
                    layer.self_attn.num_heads = new_num_heads
                    layer.self_attn.num_key_value_heads = new_num_kv_heads
                else:
                    # MoE: update the shared config (all layers share the same config object)
                    layer.self_attn.config.num_attention_heads = new_num_heads
                    layer.self_attn.config.num_key_value_heads = new_num_kv_heads
                    if hasattr(layer.self_attn, 'num_key_value_groups'):
                        layer.self_attn.num_key_value_groups = new_num_heads // new_num_kv_heads

        # Clean the gradient in the model
        model.zero_grad()
        for name, module in model.named_parameters():
            if 'weight' in name:
                module.grad = None

        del pruner

    elif args.channel_wise:
        kwargs = {
            "importance": imp,
            "global_pruning": args.global_pruning,
            "iterative_steps": args.iterative_steps,
            "ch_sparsity": args.pruning_ratio, # remove 50% channels, ResNet18 = {64, 128, 256, 512} => ResNet18_Half = {32, 64, 128, 256}
            "ignored_layers":[],
            #"round_to": model.config.num_attention_heads * 2,
            "channel_groups": {
                #layer.self_attn: layer.self_attn.num_heads for layer in model.model.layers
            },
            "customized_pruners": {
                RMSNormClass: llama_pruner.hf_rmsnorm_pruner,
                #LlamaAttention: llama_pruner.hf_attention_pruner,
            },
            "root_module_types": [RMSNormClass],
        }

        pruner = tp.pruner.MetaPruner(
            model,
            forward_prompts,
            **kwargs
        )
        model.zero_grad()

        logger.log("Start Pruning")
        for i in range(args.iterative_steps):

            if pruner_type in ['taylor']:
                example_prompts = get_examples(args.pruning_dataset, tokenizer, args.num_examples, seq_len = 64).to(input_dev)
                logger.log("Start Backwarding in iterative steps = {}...".format(i))
                loss = model(example_prompts, labels=example_prompts).loss
                logger.log("Loss = {}".format(loss))
                loss.backward()

            pruner.step()

            after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.log("After Iter {}/{}, #parameters: {}".format(i+1, args.iterative_steps, after_pruning_parameters))

        # Clean the gradient in the model
        model.zero_grad()
        for name, module in model.named_parameters():
            if 'weight' in name:
                module.grad = None

        # modify inferece-related attributes
        model.config.hidden_size = model.model.embed_tokens.weight.shape[1]
        model.zero_grad()
        
        del pruner
            
    elif args.layer_wise:
        model.model.layers = model.model.layers[:args.layer]
        after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    else:
        raise NotImplementedError
    logger.log("#Param before: {}, #Param after: {}, Ratio = {:.4f}%".format(before_pruning_parameters, after_pruning_parameters,  100.0*after_pruning_parameters/before_pruning_parameters))
    
    gc.collect()
    torch.cuda.empty_cache()

    if args.save_model:
        # 移除 accelerate dispatch hooks，否则 model.to("cpu") 会报 warning 且 hook 不可 pickle
        from accelerate.hooks import remove_hook_from_submodules
        remove_hook_from_submodules(model)

        # 移除 enable_input_require_grads 注册的 forward hook（不可 pickle 的 local function）
        model._forward_hooks.clear()
        for module in model.modules():
            module._forward_hooks.clear()
            module._forward_pre_hooks.clear()

        # 关闭 gradient checkpointing（它也会注册不可 pickle 的 hook）
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()

        logger.log("Gathering model to CPU for saving...")
        model = model.to("cpu")
        model.half()
        torch.save({
            'model': model,
            'tokenizer': tokenizer,
        }, logger.best_checkpoint_path)

    if not use_device_map:
        if args.eval_device != "cpu":
            model.half()
        model.to(args.eval_device)
    input_dev = _get_input_device(model)

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None:
        model.config.bos_token_id = tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id

    if args.test_after_train:
        logger.log("\n==================Generation Results After Pruning================\n")

        model.eval()
        with torch.no_grad():
            for prompt in prompts:
                input_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].to(input_dev)

                generation_output = model.generate(
                    input_ids=input_ids,
                    do_sample=True,
                    top_k=50,
                    max_length=args.max_seq_len,
                    top_p=args.top_p,
                    temperature=args.temperature,
                )

                result = tokenizer.decode(generation_output[0])
                logger.log(result)

        logger.log("\n==================Finish================\n")

    eval_datasets = [d.strip() for d in args.ppl_datasets.split(',') if d.strip()]
    if eval_datasets:
        ppl = PPLMetric(model, tokenizer, eval_datasets, args.max_seq_len, device=input_dev)
        logger.log("PPL after pruning: {}".format(ppl))
    else:
        logger.log("Skip PPL evaluation after pruning because --ppl_datasets is empty.")
    logger.log("Memory Requirement: {} MiB\n".format(torch.cuda.memory_allocated()/1024/1024))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pruning LLaMA (huggingface version)')

    # argument for parsing
    parser.add_argument('--base_model', type=str, default="meta-llama/Llama-2-7b-hf", help='base model name')
    parser.add_argument('--save_ckpt_log_name', type=str, default="llama_prune", help='the path for save the checkpoint and the log. The final path would be log/{your_name_here}_{pruner_type}_{pruning_ratio}')
    parser.add_argument('--pruning_ratio', type=float, default=0.5, help='pruning ratio')
    parser.add_argument('--pruner_type', type=str, default='l2', help='pruner type')

    # argument for generation
    parser.add_argument('--temperature', type=float, default=1.0, help='temperature')
    parser.add_argument('--top_p', type=float, default=0.95, help='top p')
    parser.add_argument('--max_seq_len', type=int, default=128, help='max sequence length')

    # argument for layer-wise pruning/column-wise pruning
    parser.add_argument('--channel_wise', action='store_true', help='channel wise')
    parser.add_argument('--block_wise', action='store_true', help='block wise')
    parser.add_argument('--layer_wise', action='store_true', help='layer wise')
    parser.add_argument('--layer', type=int, default=12, help='remain the previous n layers')

    parser.add_argument('--block_attention_layer_start', type=int, help='start layer of block attention layers', default=3)
    parser.add_argument('--block_attention_layer_end', type=int, help='end layer of block attention layers', default=31)
    parser.add_argument('--block_mlp_layer_start', type=int, help='start layer of block mlp layers', default=3)
    parser.add_argument('--block_mlp_layer_end', type=int, help='end layer of block mlp layers', default=31)

    parser.add_argument('--iterative_steps', type=int, default=1, help="Iteration step for pruning. Default=1")
    parser.add_argument('--grouping_strategy', type=str, default='sum', help='Reduce method for grouping')
    parser.add_argument('--global_pruning', action='store_true', help='whether global pruning')
    parser.add_argument('--taylor', type=str, default='param_first', help='choose from [vectorize, param_second, param_first, param_mix]')
    parser.add_argument('--num_examples', type=int, default=10)
    parser.add_argument('--pruning_dataset', type=str, default='wikitext2', help='calibration dataset for Taylor pruning: wikitext2 or c4')
    parser.add_argument('--ppl_datasets', type=str, default='wikitext2', help='comma-separated datasets for PPL eval; use empty string to skip')

    # general argument
    parser.add_argument('--device', type=str, default="cuda", help='device')
    parser.add_argument('--test_before_train', action='store_true', help='whether test before train')
    parser.add_argument('--eval_device', type=str, default="cuda", help='eval device')
    parser.add_argument('--test_after_train', action='store_true', help='whether test after train')
    parser.add_argument('--use_device_map', action='store_true', help='use device_map="auto" for multi-GPU loading (auto-enabled for 70B+ models)')

    parser.add_argument('--seed', type=int, default=42, help='seed')
    parser.add_argument('--save_model', action='store_true', help='if save model')
    args = parser.parse_args()

    torch_version = float('.'.join(torch.__version__.split('.')[:2]))
    args.torch_version = torch_version
    main(args)
