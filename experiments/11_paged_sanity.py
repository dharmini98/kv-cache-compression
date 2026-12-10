"""Step 11: PagedAttention with Qwen: must give exactly the same results as a normal cache."""
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvcompress.caches import PagedCache
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids, streaming_perplexity
from kvcompress.paged import PagedKVStore

BLOCK_SIZE, NUM_BLOCKS = 16, 256


def new_store(model):
    cfg = model.config
    return PagedKVStore(cfg.num_hidden_layers, NUM_BLOCKS, BLOCK_SIZE, cfg.num_key_value_heads,
                        head_dim_of(model))


def generate(model, tokenizer, prompt, cache, max_new_tokens=30):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    generated = []
    with torch.inference_mode():
        out = model(ids, past_key_values=cache, use_cache=True,
                    position_ids=torch.arange(ids.shape[1]).unsqueeze(0))
        position = ids.shape[1]
        for _ in range(max_new_tokens):
            token = out.logits[:, -1:].argmax(-1)
            generated.append(token.item())
            out = model(token, past_key_values=cache, use_cache=True,
                        position_ids=torch.tensor([[position]]))
            position += 1
    return tokenizer.decode(generated)


def main():
    tokenizer, model = load_model()
    ids = load_wikitext_ids(tokenizer, 1024)

    normal_ppl = streaming_perplexity(model, ids, DynamicCache)
    store = new_store(model)
    paged_ppl = streaming_perplexity(model, ids, lambda: PagedCache(store, "wiki"))
    print(f"Perplexity, 1,024 tokens: normal {normal_ppl:.4f} | paged {paged_ppl:.4f}")
    stats = store.stats()
    print(f"  paged cache used {stats['blocks_used']} blocks of {BLOCK_SIZE} tokens for "
          f"{stats['logical_tokens']} tokens; wasted slots: {stats['slots_used'] - stats['logical_tokens']}")
    assert abs(normal_ppl - paged_ppl) < 1e-4 * normal_ppl, "perplexity differs"

    prompt = "The three most important inventions in history are"
    normal_text = generate(model, tokenizer, prompt, DynamicCache())
    paged_text = generate(model, tokenizer, prompt, PagedCache(new_store(model), "chat"))
    print(f"\nNormal: {prompt}{normal_text}\nPaged:  {prompt}{paged_text}")
    assert normal_text == paged_text, "generated text differs"
    print("\nSanity check passed: paged storage gives identical results")


if __name__ == "__main__":
    main()