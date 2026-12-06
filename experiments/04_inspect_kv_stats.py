"""Step 4: inspect the statistics of Qwen's real keys and values, layer by layer.

Helps explain why compression hurts: huge outlier values, shared offsets, or 'attention sink' tokens.
"""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids[:, :1024]

cache = DynamicCache()
with torch.inference_mode():
    model(ids, past_key_values=cache, use_cache=True)

print(f"{'layer':>5} {'K/V':>4} {'median norm':>12} {'max |x|':>9} {'top channel':>12} "
      f"{'offset share':>13} {'token0 / median':>16}")
for i, layer in enumerate(cache.layers):
    for name, t in (("K", layer.keys), ("V", layer.values)):
        t = t[0].float()                                  # (kv_heads, tokens, head_dim)
        norms = t.norm(dim=-1)                            # length of each vector
        median_norm = norms.median().item()
        max_abs = t.abs().max().item()
        top_channel = t.abs().amax(dim=(0, 1)).argmax().item()
        # share of each vector's length that is a constant shared by all tokens
        offset_share = (t.mean(dim=1).norm(dim=-1) / norms.mean(dim=1)).max().item()
        # is the first token unusually large? ("attention sink")
        sink_ratio = (norms[:, 0] / norms.median(dim=1).values).max().item()
        print(f"{i:>5} {name:>4} {median_norm:>12.2f} {max_abs:>9.2f} {top_channel:>12} "
              f"{offset_share:>13.2f} {sink_ratio:>16.2f}")