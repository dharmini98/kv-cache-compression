"""Step 7: the time cost of real compressed storage (step C: find the bottleneck).

When the model writes one new token, for each of the 24 layers:
  write: compress + pack the new token's key/value and append it
  read:  unpack + decompress ALL stored tokens so attention can use them
This script times those steps at several text lengths, compares them with a normal cache and with
the model's own time per token, and splits the read time into unpacking vs decompressing.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `kvcompress` can be imported
from kvcompress.bitpack import unpack
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids
from kvcompress.packed_store import CompressedBlock, PackedKVStore
from kvcompress.turboquant import TurboQuantMSE

RESULTS_DIR = ROOT / "results"


def time_ms(fn, repeats: int = 5) -> float:
    """Median time of fn() in milliseconds, after one warm-up run (median ignores outliers)."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()

    tokenizer, model = load_model()
    ids = load_wikitext_ids(tokenizer, max(args.tokens))
    num_layers = model.config.num_hidden_layers
    compressor = TurboQuantMSE(head_dim_of(model), args.bits)

    rows = []
    with torch.inference_mode():
        for n in args.tokens:
            # 1. Real KV cache for n tokens, and the model's own time per new token
            cache = DynamicCache()
            model(ids[:, :n], past_key_values=cache, use_cache=True)
            next_token = ids[:, n:n + 1] if ids.shape[1] > n else ids[:, :1]
            model_ms = time_ms(lambda: model(next_token, past_key_values=cache, use_cache=True), repeats=3)

            keys = [layer.keys[..., :n, :].clone() for layer in cache.layers]
            values = [layer.values[..., :n, :].clone() for layer in cache.layers]
            new_k = [k[..., -1:, :] for k in keys]          # stand-in for one new token's key/value
            new_v = [v[..., -1:, :] for v in values]

            # 2. Normal cache: append one token per layer (Hugging Face uses torch.cat, which copies)
            normal_k, normal_v = list(keys), list(values)

            def normal_step():
                for i in range(num_layers):
                    normal_k[i] = torch.cat([normal_k[i], new_k[i]], dim=-2)
                    normal_v[i] = torch.cat([normal_v[i], new_v[i]], dim=-2)

            normal_ms = time_ms(normal_step)

            # 3. Compressed store: fill with the prompt, then time write and read per new token
            store = PackedKVStore(compressor, center_keys=True, skip_layers={0})
            start = time.perf_counter()
            for i in range(num_layers):
                store.append(i, keys[i], values[i])
            prompt_ms = (time.perf_counter() - start) * 1000

            def store_write():
                for i in range(num_layers):
                    store.append(i, new_k[i], new_v[i])

            def store_read():
                for i in range(num_layers):
                    store.get(i)

            write_ms = time_ms(store_write)
            read_ms = time_ms(store_read)

            # 4. Inside the read: unpacking (bit work) vs decompressing (TurboQuant maths)
            # (looks at the store's internal blocks directly: fine for a white-box benchmark)
            blocks = [b for layer in store._layers.values()
                      for b in layer.key_blocks + layer.value_blocks if isinstance(b, CompressedBlock)]

            def unpack_all():
                for b in blocks:
                    unpack(b.packed, compressor.bits, b.shape)

            unpacked = [(unpack(b.packed, compressor.bits, b.shape), b.norms.float()) for b in blocks]

            def decompress_all():
                for codes, norms in unpacked:
                    compressor.decompress(codes, norms)

            unpack_ms = time_ms(unpack_all)
            decompress_ms = time_ms(decompress_all)

            overhead_pct = 100 * (write_ms + read_ms) / model_ms
            row = {"tokens": n, "model_ms": model_ms, "normal_cache_ms": normal_ms,
                   "store_write_ms": write_ms, "store_read_ms": read_ms,
                   "read_unpack_ms": unpack_ms, "read_decompress_ms": decompress_ms,
                   "prompt_compress_ms": prompt_ms, "overhead_vs_model_pct": overhead_pct}
            rows.append(row)
            print(f"{n:>5} tokens | model {model_ms:7.1f} ms | normal cache {normal_ms:6.1f} ms | "
                  f"store write {write_ms:6.1f} ms, read {read_ms:7.1f} ms "
                  f"(unpack {unpack_ms:7.1f}, decompress {decompress_ms:7.1f}) | "
                  f"+{overhead_pct:.0f}% vs model")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"speed_benchmark_{args.bits}bit.json"
    out_path.write_text(json.dumps({"bits": args.bits, "results": rows}, indent=2))
    print(f"\nAll times are per new token, summed over {num_layers} layers. Saved to {out_path}")


if __name__ == "__main__":
    main()