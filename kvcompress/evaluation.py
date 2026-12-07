"""Shared evaluation helpers, so every experiment measures methods in exactly the same way."""
import math

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model(model_name: str = MODEL_NAME):
    """Load the tokenizer and model in float32 (accurate, and fast on laptop CPUs)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def head_dim_of(model) -> int:
    """Numbers per key/value vector (64 for Qwen2.5-0.5B)."""
    cfg = model.config
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def load_wikitext_ids(tokenizer, max_tokens: int) -> torch.Tensor:
    """The first max_tokens tokens of the WikiText-2 test set."""
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(data["text"])
    return tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]


def perplexity(model, ids: torch.Tensor, chunk_len: int, make_cache) -> float:
    """Perplexity over non-overlapping chunks, with a fresh cache (from make_cache) per chunk."""
    total_nll, total_tokens = 0.0, 0
    for start in range(0, ids.shape[1], chunk_len):
        chunk = ids[:, start:start + chunk_len]
        if chunk.shape[1] < 2:
            break
        cache = make_cache()
        with torch.inference_mode():
            out = model(chunk, labels=chunk, past_key_values=cache, use_cache=True)
        # Fail loudly if the model ignored our cache (a silent bug would give fake results)
        if cache.get_seq_length() != chunk.shape[1]:
            raise RuntimeError("The model did not use the cache we passed in.")
        if getattr(cache, "compressed_calls", None) == 0:
            raise RuntimeError("The cache's update() was never called.")
        n = chunk.shape[1] - 1
        total_nll += out.loss.item() * n
        total_tokens += n
    return math.exp(total_nll / total_tokens)