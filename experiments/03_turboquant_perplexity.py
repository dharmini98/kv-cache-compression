"""Step 3: WikiText-2 perplexity with a TurboQuant-compressed KV cache.

Runs the same perplexity test as the baseline, but every key and value is passed through
TurboQuant as it enters the cache. Results are saved to results/turboquant_perplexity.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `kvcompress` can be imported
from kvcompress.caches import TurboQuantCache
from kvcompress.turboquant import TurboQuantMSE

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS_DIR = ROOT / "results"


def load_wikitext_ids(tokenizer, max_tokens):
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(data["text"])
    return tokenizer(text, return_tensors="pt").input_ids[:, :max_tokens]


def perplexity(model, ids, chunk_len, make_cache):
    """Same method as the baseline: non-overlapping chunks, a fresh cache for each chunk."""
    total_nll, total_tokens = 0.0, 0
    for start in range(0, ids.shape[1], chunk_len):
        chunk = ids[:, start:start + chunk_len]
        if chunk.shape[1] < 2:
            break
        cache = make_cache()
        with torch.inference_mode():
            out = model(chunk, labels=chunk, past_key_values=cache, use_cache=True)
        # Safety check: make sure the model really stored everything in OUR cache
        if cache.get_seq_length() != chunk.shape[1]:
            raise RuntimeError("The model did not use the cache we passed in.")
        if isinstance(cache, TurboQuantCache) and cache.compressed_calls == 0:
            raise RuntimeError("TurboQuantCache.update() was never called.")
        n = chunk.shape[1] - 1
        total_nll += out.loss.item() * n
        total_tokens += n
    return math.exp(total_nll / total_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 3, 2])
    parser.add_argument("--target", choices=["both", "keys", "values"], default="both",
                        help="compress keys, values, or both")
    parser.add_argument("--center-keys", action="store_true",
                        help="subtract the mean key before compressing (fixes Qwen's key offset)")
    parser.add_argument("--skip-layers", type=int, nargs="*", default=[],
                        help="layer numbers to leave uncompressed, e.g. --skip-layers 0")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--chunk-len", type=int, default=1024)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    model.eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    num_layers = cfg.num_hidden_layers
    compress_layers = [layer for layer in range(num_layers) if layer not in args.skip_layers]
    ids = load_wikitext_ids(tokenizer, args.max_tokens)

    rows = []

    # Sanity check: a plain cache must reproduce the baseline exactly
    t0 = time.time()
    ppl = perplexity(model, ids, args.chunk_len, DynamicCache)
    print(f"No compression (sanity check): perplexity {ppl:.2f}  ({time.time() - t0:.0f} s)")
    baseline = ppl
    rows.append({"method": "none", "bits": 16, "bits_per_number": 16.0,
                 "x_smaller_than_fp16": 1.0, "perplexity": ppl, "change_pct": 0.0})

    for bits in args.bits:
        compressor = TurboQuantMSE(head_dim, bits)          # built once, reused for every chunk
        t0 = time.time()
        ppl = perplexity(model, ids, args.chunk_len,
                         lambda: TurboQuantCache(compressor, args.target, args.center_keys,
                                                 compress_layers))
        # honest memory: uncompressed layers, keys or values stay at 16 bits
        layer_avg = (len(compress_layers) * compressor.bits_per_number
                     + (num_layers - len(compress_layers)) * 16) / num_layers
        key_bits = layer_avg if args.target in ("both", "keys") else 16
        value_bits = layer_avg if args.target in ("both", "values") else 16
        bpn = (key_bits + value_bits) / 2
        change = 100 * (ppl - baseline) / baseline
        print(f"TurboQuant {bits}-bit ({args.target}): perplexity {ppl:.2f} "
              f"({change:+.1f}%)  ({time.time() - t0:.0f} s)")
        rows.append({"method": "turboquant_mse", "bits": bits, "bits_per_number": bpn,
                     "x_smaller_than_fp16": 16 / bpn, "perplexity": ppl, "change_pct": change})

    print(f"\n{'Method':<16}{'Bits/number':>12}{'x smaller':>11}{'Perplexity':>12}{'Change':>9}")
    for r in rows:
        name = "none" if r["method"] == "none" else f"TurboQuant {r['bits']}b"
        print(f"{name:<16}{r['bits_per_number']:>12.2f}{r['x_smaller_than_fp16']:>11.1f}"
              f"{r['perplexity']:>12.2f}{r['change_pct']:>+8.1f}%")

    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_centered" if args.center_keys else ""
    if args.skip_layers:
        suffix += "_skip" + "-".join(str(layer) for layer in args.skip_layers)
    out_path = RESULTS_DIR / f"turboquant_perplexity_{args.target}{suffix}.json"
    out_path.write_text(json.dumps({
        "model": MODEL_NAME, "dataset": "wikitext-2-raw-v1 test", "tokens": int(ids.shape[1]),
        "chunk_len": args.chunk_len, "target": args.target, "results": rows}, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()