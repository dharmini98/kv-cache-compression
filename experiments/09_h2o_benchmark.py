"""H2O's systems costs and benefits: cache memory, eager-attention tax, eviction bookkeeping."""
import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvcompress.caches import EvictionCache
from kvcompress.eviction import H2OPolicy
from kvcompress.evaluation import load_model, load_wikitext_ids

RESULTS_DIR = ROOT / "results"


def fill(model, cache, ids, block_size=256):
    """Read the text in blocks so eager attention never builds a huge score table."""
    for start in range(0, ids.shape[1], block_size):
        block = ids[:, start:start + block_size]
        positions = torch.arange(start, start + block.shape[1]).unsqueeze(0)
        model(block, past_key_values=cache, use_cache=True, position_ids=positions)
        if hasattr(cache, "after_step"):
            cache.after_step(None)


def cache_mb(cache):
    if isinstance(cache, EvictionCache):
        total = cache.store.kv_nbytes() + cache.store.metadata_nbytes()
    else:
        total = sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
    return total / 2**20


def time_decode(model, cache, start_position, token, repeats, output_attentions=False):
    """Median ms for the model step, and for after_step if the cache has one. First step is a warm-up."""
    model_times, bookkeeping_times = [], []
    for i in range(repeats + 1):
        positions = torch.tensor([[start_position + i]])
        t0 = time.perf_counter()
        out = model(token, past_key_values=cache, use_cache=True, position_ids=positions,
                    output_attentions=output_attentions)
        t1 = time.perf_counter()
        if hasattr(cache, "after_step"):
            cache.after_step(out.attentions if output_attentions else None)
        t2 = time.perf_counter()
        if i > 0:
            model_times.append((t1 - t0) * 1000)
            bookkeeping_times.append((t2 - t1) * 1000)
    return statistics.median(model_times), statistics.median(bookkeeping_times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = {n: {"tokens": n} for n in args.tokens}

    for impl in ("sdpa", "eager"):
        tokenizer, model = load_model(attn_implementation=impl)
        ids = load_wikitext_ids(tokenizer, max(args.tokens) + 1)
        token = ids[:, -1:]
        with torch.inference_mode():
            for n in args.tokens:
                cache = DynamicCache()
                fill(model, cache, ids[:, :n])
                rows[n][f"{impl}_full_ms"], _ = time_decode(model, cache, n, token, args.repeats)
                rows[n]["full_cache_mb"] = cache_mb(cache)
                if impl == "eager":
                    cache = EvictionCache(H2OPolicy(), args.budget)
                    fill(model, cache, ids[:, :n])
                    model_ms, bookkeeping_ms = time_decode(model, cache, n, token, args.repeats, True)
                    rows[n].update(h2o_model_ms=model_ms, h2o_bookkeeping_ms=bookkeeping_ms,
                                   h2o_cache_mb=cache_mb(cache))
                print(f"  {impl}: {n} tokens done")
        del model
        gc.collect()

    print(f"\n{'tokens':>6} | {'full MB':>8} {'H2O MB':>7} | {'sdpa full':>9} {'eager full':>10} "
          f"{'eager H2O':>9} {'H2O bookkeeping':>15}   (ms per new token)")
    for r in rows.values():
        print(f"{r['tokens']:>6} | {r['full_cache_mb']:>8.1f} {r['h2o_cache_mb']:>7.1f} | "
              f"{r['sdpa_full_ms']:>9.1f} {r['eager_full_ms']:>10.1f} {r['h2o_model_ms']:>9.1f} "
              f"{r['h2o_bookkeeping_ms']:>15.1f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"h2o_benchmark_budget{args.budget}.json"
    out_path.write_text(json.dumps({"budget": args.budget, "results": list(rows.values())}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()