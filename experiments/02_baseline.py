"""Step 2: baseline measurements with no compression.

Measures
  1. Perplexity on WikiText-2 (how well the model predicts real text; lower is better)
  2. KV cache memory at different input lengths

Results are saved to results/baseline.json so later methods can be compared against them.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # float32 on CPU: accurate, and fast on laptop CPUs (which lack fast 16-bit math)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def get_cache(out):
    """The KV cache from a model output (newer transformers call it `cache`)."""
    return getattr(out, "cache", None) or out.past_key_values


def measure_perplexity(model, tokenizer, max_tokens, chunk_len):
    """Perplexity on the start of the WikiText-2 test set, in non-overlapping chunks."""
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(data["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]

    total_nll, total_tokens = 0.0, 0
    for start in range(0, ids.shape[1], chunk_len):
        chunk = ids[:, start:start + chunk_len]
        if chunk.shape[1] < 2:
            break
        with torch.inference_mode():
            out = model(chunk, labels=chunk)   # loss = average negative log-likelihood
        n = chunk.shape[1] - 1                  # tokens actually predicted
        total_nll += out.loss.item() * n
        total_tokens += n
        print(f"  chunk at token {start:>5}: loss {out.loss.item():.3f}")

    return math.exp(total_nll / total_tokens), total_tokens


def measure_cache_size(model, tokenizer, lengths):
    """Run the model on inputs of different lengths and measure the real KV cache size."""
    filler = "The quick brown fox jumps over the lazy dog. " * 2000
    all_ids = tokenizer(filler, return_tensors="pt").input_ids
    rows = []
    for n in lengths:
        with torch.inference_mode():
            out = model(all_ids[:, :n], use_cache=True)
        cache = get_cache(out)
        nbytes = sum(layer.keys.numel() * layer.keys.element_size()
                     + layer.values.numel() * layer.values.element_size()
                     for layer in cache.layers)
        rows.append({"tokens": n, "kv_bytes": nbytes, "kv_mb": nbytes / 2**20})
        print(f"  {n:>5} tokens -> KV cache {nbytes / 2**20:7.2f} MB")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, default=8192, help="WikiText tokens to evaluate")
    parser.add_argument("--chunk-len", type=int, default=1024, help="tokens per chunk")
    args = parser.parse_args()

    tokenizer, model = load_model()
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    bytes_per_number = torch.tensor([], dtype=model.dtype).element_size()
    per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * bytes_per_number
    print(f"Model dtype: {model.dtype}  ->  expected KV cache per token: {per_token / 1024:.1f} KB")

    print("\n[1] Perplexity on WikiText-2")
    t0 = time.time()
    ppl, n_tokens = measure_perplexity(model, tokenizer, args.max_tokens, args.chunk_len)
    print(f"  Perplexity: {ppl:.2f}  ({n_tokens} tokens, {time.time() - t0:.0f} s)")

    print("\n[2] KV cache size")
    cache_rows = measure_cache_size(model, tokenizer, [128, 512, 1024, 2048])

    RESULTS_DIR.mkdir(exist_ok=True)
    results = {
        "model": MODEL_NAME,
        "dtype": str(model.dtype),
        "method": "none (baseline)",
        "perplexity": {"dataset": "wikitext-2-raw-v1 test", "tokens": n_tokens,
                       "chunk_len": args.chunk_len, "value": ppl},
        "kv_cache": {"bytes_per_token": per_token, "measured": cache_rows},
    }
    out_path = RESULTS_DIR / "baseline.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()