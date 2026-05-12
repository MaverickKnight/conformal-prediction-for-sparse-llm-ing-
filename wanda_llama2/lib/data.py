# Code adapted from https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py

import numpy as np
import random
import torch
from datasets import load_dataset

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

# Load and process wikitext2 dataset
def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    # Load train and test datasets
    traindata = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train",
        verification_mode="no_checks",
    )
    testdata = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
        verification_mode="no_checks",
    )

    # Encode datasets (limit to a subset to keep tokenization fast)
    max_train_lines = min(len(traindata), max(5000, nsamples * 16))
    max_test_lines = min(len(testdata), 1000)
    train_text = " ".join(traindata.select(range(max_train_lines))["text"])
    test_text = "\n\n".join(testdata.select(range(max_test_lines))["text"])
    trainenc = tokenizer(train_text, return_tensors="pt")
    testenc = tokenizer(test_text, return_tensors="pt")

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

# Load and process c4 dataset
def get_c4(nsamples, seed, seqlen, tokenizer):
    # Load train and validation datasets (small shard subset).
    train_files = "en/c4-train.00000-of-01024.json.gz"
    val_files = "en/c4-validation.00000-of-00008.json.gz"
    traindata = load_dataset(
        "allenai/c4",
        "allenai--c4",
        data_files={"train": train_files},
        split="train",
        verification_mode="no_checks",
    )
    valdata = load_dataset(
        "allenai/c4",
        "allenai--c4",
        data_files={"validation": val_files},
        split="validation",
        verification_mode="no_checks",
    )

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    # Prepare validation dataset
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    valenc = TokenizerWrapper(valenc)
    return trainloader, valenc

# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    if "c4" in name:
        return get_c4(nsamples, seed, seqlen, tokenizer)