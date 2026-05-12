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
import torch.nn as nn
import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import LLMPruner.torch_pruning as tp
from LLMPruner.pruner import hf_llama_pruner as llama_pruner
from LLMPruner.utils.logger import LoggerWithDepth
from LLMPruner.evaluator.ppl import PPLMetric
from LLMPruner.datasets.example_samples import get_examples
from LLMPruner.templates.prompts import prompts


def _get_layernorm_class(model):
    """Detect the LayerNorm class used by the model (Falcon uses nn.LayerNorm)."""
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            return nn.LayerNorm
    raise RuntimeError("Cannot detect LayerNorm class in model.")


def _get_input_device(model):
    """Return the device of the model's embedding layer."""
    try:
        return next(model.transformer.word_embeddings.parameters()).device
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
        args.base_model, use_fast=True, trust_remote_code=True,
    )
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    elif getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.add_special_tokens({'pad_token': '<pad>'})

    config = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)

    use_device_map = args.use_device_map or (
        hasattr(config, 'num_hidden_layers') and hasattr(config, 'hidden_size') and
        config.num_hidden_layers >= 60 and config.hidden_size >= 8000
    )

    if use_device_map:
        logger.log("Loading model with device_map='auto' for multi-GPU support")
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, config=config, trust_remote_code=True,
            device_map="auto", torch_dtype=torch.float16 if args.device != "cpu" else None,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, config=config, trust_remote_code=True,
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
                    input_ids=input_ids, do_sample=True, top_k=50,
                    max_length=args.max_seq_len, top_p=args.top_p, temperature=args.temperature,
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

    if use_device_map and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.log("Enabled gradient checkpointing to save memory during backward pass")

    # Falcon uses nn.LayerNorm, not RMSNorm
    LayerNormClass = _get_layernorm_class(model)
    logger.log("Detected norm class: {}".format(LayerNormClass.__name__))

    input_dev = _get_input_device(model)

    pruner_type = args.pruner_type.lower()
    assert pruner_type in ['random', 'l2', 'l1', 'taylor']

    for param in model.parameters():
        param.requires_grad_(True)
    before_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    forward_prompts = tokenizer(
        ["Hello world", "The quick brown fox jumps over the lazy dog."],
        return_tensors="pt", padding=True,
    ).input_ids.to(input_dev)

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

    # Falcon-7B: multi_query=True => num_kv_heads=1, head_dim = hidden_size / num_heads
    # query_key_value is a fused linear: out_features = hidden_size + 2 * head_dim (for MQA)
    head_dim = config.hidden_size // config.num_attention_heads

    if args.block_wise:
        kwargs = {
            "importance": imp,
            "global_pruning": args.global_pruning,
            "iterative_steps": args.iterative_steps,
            "ch_sparsity": args.pruning_ratio,
            "ignored_layers": [],
            "channel_groups": {},
            "consecutive_groups": {
                layer.self_attention.dense: head_dim for layer in model.transformer.h
            },
            "customized_pruners": {
                LayerNormClass: llama_pruner.hf_rmsnorm_pruner,
            },
            "root_module_types": None,
            "root_instances": (
                [model.transformer.h[i].self_attention.dense
                 for i in range(args.block_attention_layer_start, args.block_attention_layer_end)] +
                [model.transformer.h[i].mlp.dense_h_to_4h
                 for i in range(args.block_mlp_layer_start, args.block_mlp_layer_end)]
            ),
        }
        logger.log("Pruning Attention Layer = {}".format(
            list(range(args.block_attention_layer_start, args.block_attention_layer_end))))
        logger.log("Pruning MLP Layer = {}".format(
            list(range(args.block_mlp_layer_start, args.block_mlp_layer_end))))

        pruner = tp.pruner.MetaPruner(model, forward_prompts, **kwargs)
        model.zero_grad()

        logger.log("Start Pruning")
        for i in range(args.iterative_steps):
            if pruner_type in ['taylor']:
                example_prompts = get_examples(
                    args.pruning_dataset, tokenizer, args.num_examples, seq_len=64
                ).to(input_dev)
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

                for j in range(args.num_examples):
                    batch_input = example_prompts[j].unsqueeze(0)
                    loss = model(batch_input, labels=batch_input).loss / args.num_examples
                    loss.backward()
                logger.log("Loss (last sample, scaled) = {}".format(loss.item() * args.num_examples))

            pruner.step()

            # Update inference-related attributes and fix dimensions after pruning.
            # The pruner prunes dense.in_channels (= num_heads * head_dim direction)
            # and propagates to input_layernorm, word_embeddings, etc.
            # But dense.out_features and query_key_value.out_features are NOT
            # automatically adjusted. We must fix them manually.
            for layer in model.transformer.h:
                attn = layer.self_attention
                # The true new hidden_size comes from input_layernorm (which WAS pruned)
                new_hidden = layer.input_layernorm.weight.shape[0]
                new_num_heads = attn.dense.in_features // attn.head_dim
                attn.num_heads = new_num_heads
                attn.hidden_size = new_hidden
                attn.split_size = new_hidden
                if attn.multi_query:
                    attn.num_kv_heads = 1

                # Fix dense.out_features: should equal new_hidden (for residual add)
                dense = attn.dense
                if dense.out_features != new_hidden:
                    old_w = dense.weight.data  # [old_out, new_in]
                    # Keep first new_hidden rows
                    dense.weight = torch.nn.Parameter(old_w[:new_hidden, :])
                    dense.out_features = new_hidden
                    if dense.bias is not None:
                        dense.bias = torch.nn.Parameter(dense.bias.data[:new_hidden])

                # Fix query_key_value output dimension for MQA:
                # _split_heads expects out_features = (num_heads + 2) * head_dim
                qkv = attn.query_key_value
                expected_out = (new_num_heads + 2) * attn.head_dim
                if qkv.out_features != expected_out:
                    old_w = qkv.weight.data  # [old_out, new_in]
                    hd = attn.head_dim
                    q_end = new_num_heads * hd
                    kv_start = qkv.out_features - 2 * hd
                    keep_idx = list(range(q_end)) + list(range(kv_start, qkv.out_features))
                    qkv.weight = torch.nn.Parameter(old_w[keep_idx, :])
                    qkv.out_features = expected_out
                    if qkv.bias is not None:
                        qkv.bias = torch.nn.Parameter(qkv.bias.data[keep_idx])

                # Fix MLP dense_4h_to_h.out_features: should also equal new_hidden
                mlp_down = layer.mlp.dense_4h_to_h
                if mlp_down.out_features != new_hidden:
                    old_w = mlp_down.weight.data
                    mlp_down.weight = torch.nn.Parameter(old_w[:new_hidden, :])
                    mlp_down.out_features = new_hidden
                    if mlp_down.bias is not None:
                        mlp_down.bias = torch.nn.Parameter(mlp_down.bias.data[:new_hidden])

            after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.log("After Iter {}/{}, #parameters: {}".format(
                i + 1, args.iterative_steps, after_pruning_parameters))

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
            "ch_sparsity": args.pruning_ratio,
            "ignored_layers": [],
            "channel_groups": {},
            "customized_pruners": {
                LayerNormClass: llama_pruner.hf_rmsnorm_pruner,
            },
            "root_module_types": [LayerNormClass],
        }

        pruner = tp.pruner.MetaPruner(model, forward_prompts, **kwargs)
        model.zero_grad()

        logger.log("Start Pruning")
        for i in range(args.iterative_steps):
            if pruner_type in ['taylor']:
                example_prompts = get_examples(
                    args.pruning_dataset, tokenizer, args.num_examples, seq_len=64
                ).to(input_dev)
                logger.log("Start Backwarding in iterative steps = {}...".format(i))
                loss = model(example_prompts, labels=example_prompts).loss
                logger.log("Loss = {}".format(loss))
                loss.backward()

            pruner.step()

            # Same post-pruning fixup as block_wise branch
            for layer in model.transformer.h:
                attn = layer.self_attention
                new_hidden = layer.input_layernorm.weight.shape[0]
                new_num_heads = attn.dense.in_features // attn.head_dim
                attn.num_heads = new_num_heads
                attn.hidden_size = new_hidden
                attn.split_size = new_hidden
                if attn.multi_query:
                    attn.num_kv_heads = 1

                dense = attn.dense
                if dense.out_features != new_hidden:
                    dense.weight = torch.nn.Parameter(dense.weight.data[:new_hidden, :])
                    dense.out_features = new_hidden
                    if dense.bias is not None:
                        dense.bias = torch.nn.Parameter(dense.bias.data[:new_hidden])

                qkv = attn.query_key_value
                expected_out = (new_num_heads + 2) * attn.head_dim
                if qkv.out_features != expected_out:
                    hd = attn.head_dim
                    q_end = new_num_heads * hd
                    kv_start = qkv.out_features - 2 * hd
                    keep_idx = list(range(q_end)) + list(range(kv_start, qkv.out_features))
                    qkv.weight = torch.nn.Parameter(qkv.weight.data[keep_idx, :])
                    qkv.out_features = expected_out
                    if qkv.bias is not None:
                        qkv.bias = torch.nn.Parameter(qkv.bias.data[keep_idx])

                mlp_down = layer.mlp.dense_4h_to_h
                if mlp_down.out_features != new_hidden:
                    mlp_down.weight = torch.nn.Parameter(mlp_down.weight.data[:new_hidden, :])
                    mlp_down.out_features = new_hidden
                    if mlp_down.bias is not None:
                        mlp_down.bias = torch.nn.Parameter(mlp_down.bias.data[:new_hidden])

            after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.log("After Iter {}/{}, #parameters: {}".format(
                i + 1, args.iterative_steps, after_pruning_parameters))

        model.zero_grad()
        for name, module in model.named_parameters():
            if 'weight' in name:
                module.grad = None

        model.config.hidden_size = model.transformer.word_embeddings.weight.shape[1]
        model.zero_grad()
        del pruner

    elif args.layer_wise:
        model.transformer.h = model.transformer.h[:args.layer]
        after_pruning_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    else:
        raise NotImplementedError

    logger.log("#Param before: {}, #Param after: {}, Ratio = {:.4f}%".format(
        before_pruning_parameters, after_pruning_parameters,
        100.0 * after_pruning_parameters / before_pruning_parameters))

    gc.collect()
    torch.cuda.empty_cache()

    if args.save_model:
        from accelerate.hooks import remove_hook_from_submodules
        remove_hook_from_submodules(model)
        model._forward_hooks.clear()
        for module in model.modules():
            module._forward_hooks.clear()
            module._forward_pre_hooks.clear()
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()

        logger.log("Gathering model to CPU for saving...")
        model = model.to("cpu")
        model.half()

        # Fix pickle error for trust_remote_code models (e.g. Falcon):
        # dynamically imported classes need to be resolvable in sys.modules
        model_cls = type(model)
        expected_module = model_cls.__module__
        if expected_module not in sys.modules:
            import importlib
            try:
                sys.modules[expected_module] = importlib.import_module(expected_module)
            except Exception:
                pass
        # Also ensure the class attribute on the module points to the same object
        mod = sys.modules.get(expected_module)
        if mod is not None and hasattr(mod, model_cls.__name__):
            if getattr(mod, model_cls.__name__) is not model_cls:
                setattr(mod, model_cls.__name__, model_cls)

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
                    input_ids=input_ids, do_sample=True, top_k=50,
                    max_length=args.max_seq_len, top_p=args.top_p, temperature=args.temperature,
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
    logger.log("Memory Requirement: {} MiB\n".format(torch.cuda.memory_allocated() / 1024 / 1024))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pruning Falcon (huggingface version)')

    parser.add_argument('--base_model', type=str, default="tiiuae/falcon-7b", help='base model name')
    parser.add_argument('--save_ckpt_log_name', type=str, default="falcon_prune", help='the path for save the checkpoint and the log')
    parser.add_argument('--pruning_ratio', type=float, default=0.5, help='pruning ratio')
    parser.add_argument('--pruner_type', type=str, default='l2', help='pruner type')

    parser.add_argument('--temperature', type=float, default=1.0, help='temperature')
    parser.add_argument('--top_p', type=float, default=0.95, help='top p')
    parser.add_argument('--max_seq_len', type=int, default=128, help='max sequence length')

    parser.add_argument('--channel_wise', action='store_true', help='channel wise')
    parser.add_argument('--block_wise', action='store_true', help='block wise')
    parser.add_argument('--layer_wise', action='store_true', help='layer wise')
    parser.add_argument('--layer', type=int, default=12, help='remain the previous n layers')

    parser.add_argument('--block_attention_layer_start', type=int, default=3)
    parser.add_argument('--block_attention_layer_end', type=int, default=31)
    parser.add_argument('--block_mlp_layer_start', type=int, default=3)
    parser.add_argument('--block_mlp_layer_end', type=int, default=31)

    parser.add_argument('--iterative_steps', type=int, default=1)
    parser.add_argument('--grouping_strategy', type=str, default='sum')
    parser.add_argument('--global_pruning', action='store_true')
    parser.add_argument('--taylor', type=str, default='param_first')
    parser.add_argument('--num_examples', type=int, default=10)
    parser.add_argument('--pruning_dataset', type=str, default='wikitext2')
    parser.add_argument('--ppl_datasets', type=str, default='wikitext2')

    parser.add_argument('--device', type=str, default="cuda")
    parser.add_argument('--test_before_train', action='store_true')
    parser.add_argument('--eval_device', type=str, default="cuda")
    parser.add_argument('--test_after_train', action='store_true')
    parser.add_argument('--use_device_map', action='store_true')

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_model', action='store_true')
    args = parser.parse_args()

    torch_version = float('.'.join(torch.__version__.split('.')[:2]))
    args.torch_version = torch_version
    main(args)
