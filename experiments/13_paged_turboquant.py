"""Step 13: real PagedAttention + TurboQuant: accuracy vs earlier TurboQuant, and measured capacity in 1 GB."""
import json
import random
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvcompress.caches import PagedCache, TurboQuantCache
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids, streaming_perplexity
from kvcompress.paged import PagedKVStore
from kvcompress.paged_turboquant import PagedTurboQuantStore
from kvcompress.turboquant import TurboQuantMSE

BLOCK_SIZE, BUDGET, SYSTEM_LEN, MAX_LEN = 16, 1024 * 2**20, 256, 2048
RESULTS_DIR = ROOT / "results"


def make_requests(n=2000, seed=0):
    rng = random.Random(seed)
    return [min(SYSTEM_LEN + rng.randint(32, 1024) + rng.randint(16, 512), MAX_LEN) for _ in range(n)]


def capacity(num_blocks, requests):
    store = PagedKVStore(1, num_blocks, BLOCK_SIZE, 1, 1)
    store.add_sequence("system")
    store.reserve("system", SYSTEM_LEN)
    for i, total in enumerate(requests):
        try:
            store.fork("system", i)
            store.reserve(i, total - SYSTEM_LEN)
        except MemoryError:
            return i
    return len(requests)


def main():
    tokenizer, model = load_model()
    cfg = model.config
    layers, heads, dim = cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim_of(model)
    compressor = TurboQuantMSE(dim, 4)
    ids = load_wikitext_ids(tokenizer, 1024)

    full = streaming_perplexity(model, ids, DynamicCache)
    fake = streaming_perplexity(model, ids, lambda: TurboQuantCache(compressor, "both", True, range(1, layers)))
    store = PagedTurboQuantStore(compressor, layers, 128, BLOCK_SIZE, heads, dim, skip_layers=(0,))
    real = streaming_perplexity(model, ids, lambda: PagedCache(store, "wiki"))
    store32 = PagedTurboQuantStore(compressor, layers, 128, BLOCK_SIZE, heads, dim, skip_layers=(0,), raw_dtype=torch.float32)
    real32 = streaming_perplexity(model, ids, lambda: PagedCache(store32, "wiki"))
    print(f"Perplexity, 1,024 tokens: full cache {full:.3f} | TurboQuant (earlier, fake) {fake:.3f}")
    print(f"  paged + TurboQuant (real), layer 0 in 16-bit: {real:.3f}")
    print(f"  paged + TurboQuant (real), layer 0 in 32-bit: {real32:.3f}")
    assert abs(real32 - fake) < 0.005 * fake, "real combination does not match TurboQuant"

    fp16_block = PagedKVStore(layers, 1, BLOCK_SIZE, heads, dim, dtype=torch.float16).bytes_per_block()
    tq_block = PagedTurboQuantStore(compressor, layers, 1, BLOCK_SIZE, heads, dim, skip_layers=(0,)).bytes_per_block()
    requests = make_requests()
    paged_fit = capacity(BUDGET // fp16_block, requests)
    tq_fit = capacity(BUDGET // tq_block, requests)
    print(f"\nBytes per block (16 tokens, all layers): float16 {fp16_block:,} | paged + TurboQuant {tq_block:,} "
          f"({fp16_block / tq_block:.2f}x smaller)")
    print(f"Conversations in 1 GB (with prompt sharing): paged {paged_fit} | paged + TurboQuant {tq_fit} "
          f"(earlier estimate: 368)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "paged_turboquant.json"
    out_path.write_text(json.dumps({
        "perplexity": {"full": full, "turboquant_fake": fake, "paged_turboquant": real,
                       "paged_turboquant_layer0_fp32": real32},
        "bytes_per_block": {"fp16": fp16_block, "paged_turboquant": tq_block},
        "conversations_in_1gb": {"paged": paged_fit, "paged_turboquant": tq_fit}}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()