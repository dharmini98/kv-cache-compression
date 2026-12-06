"""Step 1: load Qwen2.5-0.5B, generate text, and inspect its KV cache."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# 1. Generate text to check the model works
inputs = tokenizer("The capital of France is", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=20)
print("Generated:", tokenizer.decode(output[0], skip_special_tokens=True))

# 2. Model architecture
cfg = model.config
print(f"\nLayers: {cfg.num_hidden_layers}")
print(f"Attention heads: {cfg.num_attention_heads}")
print(f"KV heads: {cfg.num_key_value_heads}")
print(f"Head dimension: {cfg.hidden_size // cfg.num_attention_heads}")

# 3. Inspect the KV cache for a short and a longer input
for text in ["Hello world", "The quick brown fox jumps over the lazy dog " * 10]:
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
    keys = out.past_key_values.layers[0].keys
    print(f"\nInput tokens: {inputs['input_ids'].shape[1]}")
    print(f"Layer 0 keys shape (batch, kv_heads, tokens, head_dim): {tuple(keys.shape)}")