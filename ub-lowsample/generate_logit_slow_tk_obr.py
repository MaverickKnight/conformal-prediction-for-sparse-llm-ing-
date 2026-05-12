import json
import os
import sys
import random
import torch
import argparse
import pickle
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformers import LlamaForCausalLM, GenerationConfig
from tqdm import tqdm
import prompt as pt
from sample_selection import build_output_suffix, get_demo_ids_from_source, select_eval_data

# OBR imports
OBR_QUAROT_PATH = os.path.join(os.path.dirname(__file__), "../OBR/QuaRot")
sys.path.insert(0, os.path.abspath(OBR_QUAROT_PATH))

options = ["Answer: A", "Answer: B", "Answer: C", "Answer: D", "Answer: E", "Answer: F"]

def load_data(data_file):
    data = json.load(open(data_file, "r"))
    return data


def read_model_config_dict(model_path):
    config_file = os.path.join(model_path, "config.json")
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_qwen_compatible_config(model_path):
    config_dict = read_model_config_dict(model_path)

    if config_dict.get("model_type") == "qwen3":
        print("Detected qwen3 config. Falling back to Qwen2-compatible loading for current Transformers.")
        config_dict["model_type"] = "qwen2"
        config_dict["architectures"] = ["Qwen2ForCausalLM"]

    model_type = config_dict.pop("model_type")
    return AutoConfig.for_model(model_type, **config_dict)


def load_qwen_model(model_path):
    config_dict = read_model_config_dict(model_path)
    model_type = config_dict.get("model_type")

    try:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        print(f"Loading Qwen model with config class: {config.__class__.__name__}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        return model
    except Exception as exc:
        if model_type == "qwen3":
            print(
                "Current Transformers cannot natively load Qwen3 here. "
                "Falling back to the same Qwen2-compatible path used in "
                "LLM-Uncertainty-Bench/generate_logit_slow_tk.py."
            )
            qwen_config = load_qwen_compatible_config(model_path)
            return AutoModelForCausalLM.from_pretrained(
                model_path,
                config=qwen_config,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
        raise exc


def load_obr_model(args):
    """Load a model compressed with OBR (rotation + wanda sparsity + quantization)."""
    import model_utils as obr_model_utils
    import rotation_utils, quant_utils, hadamard_utils

    class OBRArgs:
        rotate = True
        rotate_mode = 'hadamard'
        rotation_seed = -1
        fp32_had = False
        a_bits = args.a_bits
        a_groupsize = args.a_groupsize
        a_asym = False
        a_clip_ratio = 1.0
        v_bits = args.v_bits
        v_groupsize = args.v_groupsize
        k_bits = args.k_bits
        k_groupsize = args.k_groupsize
        k_asym = False
        k_clip_ratio = 1.0
        k_pre_rope = False
        int8_down_proj = False

    obr_args = OBRArgs()

    model = obr_model_utils.get_model(args.model, None)
    model.eval()

    rotation_utils.fuse_layer_norms(model)
    rotation_utils.rotate_model(model, obr_args)
    quant_utils.add_actquant(model)

    qlayers = quant_utils.find_qlayers(model)
    for name in qlayers:
        if 'down_proj' in name:
            had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
            qlayers[name].online_full_had = True
            qlayers[name].had_K = had_K
            qlayers[name].K = K
            qlayers[name].fp32_had = obr_args.fp32_had
        if 'o_proj' in name:
            had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
            qlayers[name].online_partial_had = True
            qlayers[name].had_K = had_K
            qlayers[name].K = K
            qlayers[name].had_dim = model.config.hidden_size // model.config.num_attention_heads
            qlayers[name].fp32_had = obr_args.fp32_had

    # Load quantized weights
    print(f"Loading OBR quantized weights from {args.qmodel_path}")
    state_dict = torch.load(args.qmodel_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = min(tokenizer.model_max_length, 2048)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # distribute across GPUs
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory
    max_memory = get_balanced_memory(model, no_split_module_classes=['LlamaDecoderLayer'])
    device_map = infer_auto_device_map(model, max_memory=max_memory, no_split_module_classes=['LlamaDecoderLayer'])
    model = dispatch_model(model, device_map=device_map)
    model.eval()
    return tokenizer, model


def load_model(args):
    if args.qmodel_path:
        return load_obr_model(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = min(tokenizer.model_max_length, 2048)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = LlamaForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    return tokenizer, model

def get_fewshot_exps(data, demo_ids):
    # extract demonstrations
    fewshot_exps = []
    for idx in demo_ids:
        fewshot_exps.append(data[idx])
        assert data[idx]["id"] == idx
    return fewshot_exps

def format_example(example, prompt, with_answer=False):
    # QA
    if example["source"] == "MMLU":
        prompt += "Question: " + example["question"] + "\nChoices:\n"
    # Reading Comprehension
    elif example["source"] == "CosmosQA":
        prompt += "Context: " + example["context"] + "\n" + "Question: " + example["question"] + "\nChoices:\n"
    # Commonsense NLI
    elif example["source"] == "HellaSwag":
        prompt += "Context: " + example["context"] + "\n" + "Question: " + example["question"] + "\nChoices:\n"
    # Dialogue Response Selection
    elif example["source"] == "Halu-OpenDialKG":
        prompt += "Dialogue: " + example["context"] + "\n" + "Question: " + example["question"] + "\nChoices:\n"
    # Document Summarization
    elif example["source"] == "Halu-CNN/DailyMail":
        prompt += "Document: " + example["context"] + "\n" + "Question: " + example["question"] + "\nChoices:\n"
    else:
        raise NotImplementedError("Not supported dataset.")
    for k, v in example["choices"].items():
        prompt += k + ". " + str(v) + "\n"
    prompt += "Answer:"
    if with_answer:
        prompt += " " + example["answer"] + "\n"
    return prompt

def format_base_prompt(example, args, fewshot_exps=None):
    exp = {}
    exp["id"] = example["id"]
    if args.few_shot == 0 and not args.cot:
        prompt = ""
    elif args.few_shot > 0 and not args.cot:
        prompt = ""
        for fs_exp in fewshot_exps:
            prompt = format_example(fs_exp, prompt, with_answer=True)
    elif args.few_shot == 0 and args.cot:
        prompt = pt.base_cot_prompt
    else:
        raise NotImplementedError("Not supported method.")
    prompt = format_example(example, prompt)
    exp["prompt"] = prompt
    return exp

def format_shared_prompt(example, args, fewshot_exps=None):
    exp = {}
    exp["id"] = example["id"]
    if args.few_shot == 0 and not args.cot:
        prompt = pt.shared_zero_prompt
    elif args.few_shot > 0 and not args.cot:
        prompt = pt.shared_few_prompt
        for fs_exp in fewshot_exps:
            prompt = format_example(fs_exp, prompt, with_answer=True)
        prompt += "\nNow make your best effort and select the correct answer for the following question. You only need to output the option.\n\n"
    elif args.few_shot == 0 and args.cot:
        prompt = pt.shared_cot_prompt
    else:
        raise NotImplementedError("Not supported method.")
    prompt = format_example(example, prompt)
    exp["prompt"] = prompt
    return exp

def format_task_prompt(example, args, fewshot_exps=None):
    exp = {}
    exp["id"] = example["id"]
    if args.few_shot == 0 and not args.cot:
        pt_dict = json.loads(pt.task_zero_prompt, strict=False)
        prompt = pt_dict[example["source"]]
    elif args.few_shot > 0 and not args.cot:
        pt_dict = json.loads(pt.task_few_prompt, strict=False)
        prompt = pt_dict[example["source"]]
        for fs_exp in fewshot_exps:
            prompt = format_example(fs_exp, prompt, with_answer=True)
        prompt += "\nNow make your best effort and select the correct answer for the following question. You only need to output the option.\n\n"
    elif args.few_shot == 0 and args.cot:
        pt_dict = json.loads(pt.task_cot_prompt, strict=False)
        prompt = pt_dict[example["source"]]
    else:
        raise NotImplementedError("Not supported method.")
    prompt = format_example(example, prompt)
    exp["prompt"] = prompt
    return exp

def prepare_inputs(tokenizer, exp):
    inputs = tokenizer(exp["prompt"], return_tensors="pt", truncation=True)
    for k in inputs:
        if torch.is_tensor(inputs[k]):
            inputs[k] = inputs[k].to("cuda")
    return inputs

def log_softmax(logits):
    logits = logits - max(logits)
    return F.log_softmax(logits, dim=0)

def get_model_outputs(model, tokenizer, data):
    all_outputs = []
    option_ids = [tokenizer.encode(opt)[-1] for opt in options]
    for idx, exp in enumerate(tqdm(data)):
        inputs = prepare_inputs(tokenizer, exp)
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits.detach()
        logits = logits[:, -1, :] # logits of the last token, [batch_size, vocab_size]
        logits_full = logits.squeeze(0) # because batch_size is 1
        logits_options = logits_full[option_ids]
        # assert len(logits_options) == 6
        out = {}
        out["id"] = exp["id"]
        out["logits_options"] = logits_options.float().cpu().numpy()
        # out["logits_full"] = logits_full.float().cpu().numpy()
        # log_probs = log_softmax(logits_full.float())
        # log_probs_options = log_probs[option_ids]
        # out["log_probs_options"] = log_probs_options.cpu().numpy()
        all_outputs.append(out)
    return all_outputs

def main(args):
    # all_data_files = os.listdir(args.data_path)
    # all_data_files = [file for file in all_data_files if ".json" in file]
    if args.file != "xxx.json":
        all_data_files = [args.file]
    else:
        all_data_files = ['mmlu_10k.json', 'cosmosqa_10k.json', 'hellaswag_10k.json', 'halu_dialogue.json', "halu_summarization.json"]
    print(all_data_files)

    tokenizer, model = load_model(args)
    print(model.hf_device_map)

    for file in all_data_files:
        data = load_data(os.path.join(args.data_path, file))
        demo_ids = get_demo_ids_from_source(data[0]["source"], args.few_shot)
        if args.few_shot > 0:
            fewshot_exps = get_fewshot_exps(data, demo_ids)
        else:
            fewshot_exps = None

        eval_data = select_eval_data(data, args.sample_size, demo_ids)
        prompt_data = []
        for datum in eval_data:
            if args.prompt_method == "base":
                prompt_data.append(format_base_prompt(datum, args, fewshot_exps=fewshot_exps))
            elif args.prompt_method == "shared":
                prompt_data.append(format_shared_prompt(datum, args, fewshot_exps=fewshot_exps))
            elif args.prompt_method == "task":
                prompt_data.append(format_task_prompt(datum, args, fewshot_exps=fewshot_exps))
        print(f"There are {len(prompt_data)} evaluation data in {file}.")
        model_outputs = get_model_outputs(model, tokenizer, prompt_data)

        save_file = args.model.split("/")[-1] + "_" + file.split(".json")[0] + "_" + args.prompt_method
        save_file += "_icl" + str(args.few_shot)
        if args.cot:
            save_file += "_cot"
        save_file += build_output_suffix(args.sample_size, len(prompt_data))
        save_file = os.path.join(args.output_dir, save_file)

        os.makedirs(args.output_dir, exist_ok=True)
        with open(save_file + ".pkl", "wb") as f:
            pickle.dump(model_outputs, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Base model path (local or HF id)')
    parser.add_argument('--qmodel_path', type=str, default=None, help='Path to OBR quantized .pt weights')
    # OBR quant config (only used when --qmodel_path is set)
    parser.add_argument('--a_bits', type=int, default=4)
    parser.add_argument('--a_groupsize', type=int, default=-1)
    parser.add_argument('--v_bits', type=int, default=4)
    parser.add_argument('--v_groupsize', type=int, default=-1)
    parser.add_argument('--k_bits', type=int, default=4)
    parser.add_argument('--k_groupsize', type=int, default=-1)
    parser.add_argument('--data_path', type=str, default="data")
    parser.add_argument('--file', type=str, default="xxx.json")
    parser.add_argument('--prompt_method', type=str, default="base")
    parser.add_argument('--output_dir', type=str, default='outputs')
    parser.add_argument('--few_shot', type=int, default=0)
    parser.add_argument('--cot', action="store_true", default=False)
    parser.add_argument('--sample_size', type=int, default=0)
    args = parser.parse_args()

    main(args)
