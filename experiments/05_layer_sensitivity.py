"""Step 5: which layers' keys are most sensitive to TurboQuant compression?

Compresses the KEYS of one layer at a time (centered TurboQuant) while every other layer stays
uncompressed, and measures perplexity. Layers that cause big jumps are 'fragile' and are
candidates for protection (no compression, or more bits).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `kvcompress` can be imported
from kvcompress.caches import TurboQuantCache
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids, perplexity
from kvcompress.turboquant import TurboQuantMSE

RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048, help="fewer tokens = faster")
    parser.add_argument("--chunk-len", type=int, default=1024)
    parser.add_argument("--no-center", action="store_true", help="turn key centering off")
    args = parser.parse_args()
    center = not args.no_center

    tokenizer, model = load_model()
    ids = load_wikitext_ids(tokenizer, args.max_tokens)
    num_layers = model.config.num_hidden_layers
    compressor = TurboQuantMSE(head_dim_of(model), args.bits)   # built once, reused

    baseline = perplexity(model, ids, args.chunk_len, DynamicCache)
    print(f"No compression: perplexity {baseline:.2f}  ({ids.shape[1]} tokens)\n")

    rows = []
    t0 = time.time()
    for layer in range(num_layers):
        # `layer=layer` freezes the current layer number inside the lambda
        ppl = perplexity(model, ids, args.chunk_len,
                         lambda layer=layer: TurboQuantCache(
                             compressor, "keys", center_keys=center, layers={layer}))
        change = 100 * (ppl - baseline) / baseline
        rows.append({"layer": layer, "perplexity": ppl, "change_pct": change})
        print(f"  keys of layer {layer:>2} compressed: perplexity {ppl:7.2f}  ({change:+6.1f}%)")
    print(f"\n{num_layers} layers tested in {time.time() - t0:.0f} s")

    print("\nMost fragile layers:")
    for r in sorted(rows, key=lambda r: r["change_pct"], reverse=True)[:5]:
        print(f"  layer {r['layer']:>2}: {r['change_pct']:+.1f}%")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"layer_sensitivity_keys_{args.bits}bit{'' if center else '_uncentered'}.json"
    out_path.write_text(json.dumps({
        "bits": args.bits, "center_keys": center, "tokens": int(ids.shape[1]),
        "baseline_perplexity": baseline, "layers": rows}, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()