"""Step 10: needle-in-a-haystack: can each method recall one fact hidden in a long text?"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kvcompress.caches import EvictionCache, TurboQuantCache
from kvcompress.eviction import H2OPolicy, StreamingLLMPolicy
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids
from kvcompress.turboquant import TurboQuantMSE

RESULTS_DIR = ROOT / "results"


def encode(tokenizer, text):
    return tokenizer(text, return_tensors="pt").input_ids


def build_prompt(tokenizer, haystack, length, depth, code):
    intro = encode(tokenizer, "There is a secret code hidden in this text. Remember it.\n\n")
    needle = encode(tokenizer, f" The secret code is {code}. Remember it: {code}. ")
    question = encode(tokenizer, "\n\nWhat is the secret code? The secret code is")
    filler_len = length - intro.shape[1] - needle.shape[1] - question.shape[1]
    filler = haystack[:, :filler_len]
    cut = int(depth * filler_len)
    return torch.cat([intro, filler[:, :cut], needle, filler[:, cut:], question], dim=1)


def generate(model, ids, make_cache, needs_attention, block_size, max_new_tokens=8):
    """Read the prompt in blocks (evicting as it goes), then generate greedily."""
    cache = make_cache()
    with torch.inference_mode():
        for start in range(0, ids.shape[1], block_size):
            block = ids[:, start:start + block_size]
            positions = torch.arange(start, start + block.shape[1]).unsqueeze(0)
            out = model(block, past_key_values=cache, use_cache=True, position_ids=positions,
                        output_attentions=needs_attention)
            if hasattr(cache, "after_step"):
                cache.after_step(out.attentions if needs_attention else None)
        generated, position = [], ids.shape[1]
        token = out.logits[:, -1:].argmax(-1)
        for _ in range(max_new_tokens):
            generated.append(token.item())
            out = model(token, past_key_values=cache, use_cache=True,
                        position_ids=torch.tensor([[position]]), output_attentions=needs_attention)
            if hasattr(cache, "after_step"):
                cache.after_step(out.attentions if needs_attention else None)
            position += 1
            token = out.logits[:, -1:].argmax(-1)
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048])
    parser.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=64)
    args = parser.parse_args()

    tokenizer, model = load_model(attn_implementation="eager")
    haystack_all = load_wikitext_ids(tokenizer, max(args.lengths) * (args.trials + 1))
    num_layers = model.config.num_hidden_layers
    compressor = TurboQuantMSE(head_dim_of(model), 4)
    methods = {
        "Full cache": (DynamicCache, False),
        f"H2O ({args.budget})": (lambda: EvictionCache(H2OPolicy(), args.budget), True),
        f"StreamingLLM ({args.budget})": (lambda: EvictionCache(StreamingLLMPolicy(), args.budget), False),
        "TurboQuant 4-bit": (lambda: TurboQuantCache(compressor, "both", True, range(1, num_layers)), False),
    }

    rng = random.Random(0)
    results = {name: {} for name in methods}
    start_time = time.time()
    for length in args.lengths:
        for depth in args.depths:
            hits = {name: 0 for name in methods}
            for trial in range(args.trials):
                code = str(rng.randint(10000, 99999))
                offset = trial * max(args.lengths)
                ids = build_prompt(tokenizer, haystack_all[:, offset:], length, depth, code)
                for name, (make_cache, needs_attention) in methods.items():
                    answer = tokenizer.decode(generate(model, ids, make_cache, needs_attention, args.block_size))
                    hits[name] += code in answer
            for name in methods:
                results[name][f"{length}@{depth}"] = hits[name] / args.trials
            summary = ", ".join(f"{name} {hits[name]}/{args.trials}" for name in methods)
            print(f"  {length} tokens, needle at {depth:.0%}: {summary}  ({time.time() - start_time:.0f} s)")

    cells = list(next(iter(results.values())).keys())
    print(f"\n{'method':<20}" + "".join(f"{c:>11}" for c in cells) + f"{'overall':>9}")
    for name, row in results.items():
        overall = 100 * sum(row.values()) / len(row)
        print(f"{name:<20}" + "".join(f"{100 * row[c]:>10.0f}%" for c in cells) + f"{overall:>8.0f}%")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "needle_in_haystack.json"
    out_path.write_text(json.dumps({"budget": args.budget, "trials": args.trials,
                                    "block_size": args.block_size, "results": results}, indent=2))
    print(f"\nCells are 'length@depth'. Saved to {out_path}")


if __name__ == "__main__":
    main()