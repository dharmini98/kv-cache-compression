"""Step 8: streaming perplexity with H2O and StreamingLLM eviction vs TurboQuant."""
import argparse
import json
import sys
import time
from pathlib import Path

from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvcompress.caches import EvictionCache, TurboQuantCache
from kvcompress.eviction import H2OPolicy, StreamingLLMPolicy
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids, streaming_perplexity
from kvcompress.turboquant import TurboQuantMSE

RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+", default=[512, 256, 128])
    args = parser.parse_args()

    tokenizer, model = load_model(attn_implementation="eager")
    ids = load_wikitext_ids(tokenizer, args.tokens)
    num_layers = model.config.num_hidden_layers
    rows = []

    def run(method, memory_pct, make_cache, needs_attention=False):
        start = time.time()
        ppl = streaming_perplexity(model, ids, make_cache, args.block_size, needs_attention)
        rows.append({"method": method, "memory_pct": memory_pct, "perplexity": ppl})
        print(f"  {method:<34} memory {memory_pct:5.1f}%  perplexity {ppl:7.2f}  ({time.time() - start:.0f} s)")
        return ppl

    full = run("none (full cache)", 100.0, DynamicCache)
    sanity = run("H2O, budget > text (sanity)", 100.0,
                 lambda: EvictionCache(H2OPolicy(), args.tokens + args.block_size), True)
    if abs(sanity - full) > 1e-3 * full:
        raise RuntimeError(f"Sanity check failed: {sanity:.4f} vs {full:.4f}")

    for budget in args.budgets:
        pct = 100 * budget / args.tokens
        run(f"H2O, {budget} tokens", pct, lambda: EvictionCache(H2OPolicy(), budget), True)
        run(f"StreamingLLM, {budget} tokens", pct, lambda: EvictionCache(StreamingLLMPolicy(), budget))

    compressor = TurboQuantMSE(head_dim_of(model), 4)
    tq_pct = 100 * ((num_layers - 1) * compressor.bits_per_number + 16) / num_layers / 16
    run("TurboQuant 4-bit (centered, skip 0)", tq_pct,
        lambda: TurboQuantCache(compressor, "both", True, range(1, num_layers)))

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "eviction_perplexity.json"
    out_path.write_text(json.dumps({"tokens": args.tokens, "block_size": args.block_size,
                                    "results": rows}, indent=2))
    print(f"\nMemory = share of the full cache at the end of the text. Saved to {out_path}")


if __name__ == "__main__":
    main()