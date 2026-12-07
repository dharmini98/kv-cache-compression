"""Step 6: measure the REAL memory of TurboQuant-compressed KV on Qwen's actual keys and values.

Runs Qwen on WikiText-2 text, takes the real KV cache from all layers, stores it in
PackedKVStore (bit-packed codes + float16 norms, centered keys, protected layers uncompressed)
and counts the bytes actually held. Compares measured savings with the ones we calculated.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so `kvcompress` can be imported
from kvcompress.evaluation import head_dim_of, load_model, load_wikitext_ids
from kvcompress.packed_store import PackedKVStore
from kvcompress.turboquant import TurboQuantMSE

RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 3, 2])
    parser.add_argument("--skip-layers", type=int, nargs="*", default=[0])
    args = parser.parse_args()

    tokenizer, model = load_model()
    ids = load_wikitext_ids(tokenizer, max(args.tokens))
    num_layers = model.config.num_hidden_layers
    num_compressed = num_layers - len(args.skip_layers)
    compressors = {bits: TurboQuantMSE(head_dim_of(model), bits) for bits in args.bits}

    print(f"\n{'tokens':>7} {'bits':>5} {'fp16 MB':>9} {'stored MB':>10} {'measured':>9} {'calculated':>11}")
    rows = []
    for n in args.tokens:
        cache = DynamicCache()
        with torch.inference_mode():
            model(ids[:, :n], past_key_values=cache, use_cache=True)   # Qwen's real KV cache
            for bits, compressor in compressors.items():
                store = PackedKVStore(compressor, center_keys=True, skip_layers=args.skip_layers)
                for layer_idx, layer in enumerate(cache.layers):
                    store.append(layer_idx, layer.keys, layer.values)
                fp16_bytes, stored_bytes = store.fp16_nbytes(), store.nbytes()
                measured = fp16_bytes / stored_bytes
                avg_bits = (num_compressed * compressor.bits_per_number
                            + len(args.skip_layers) * 16) / num_layers
                calculated = 16 / avg_bits
                rows.append({"tokens": n, "bits": bits, "fp16_bytes": fp16_bytes,
                             "stored_bytes": stored_bytes, "measured_x": measured,
                             "calculated_x": calculated})
                print(f"{n:>7} {bits:>5} {fp16_bytes / 2**20:>9.2f} {stored_bytes / 2**20:>10.2f} "
                      f"{measured:>8.2f}x {calculated:>10.2f}x")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "real_memory.json"
    out_path.write_text(json.dumps({"skip_layers": args.skip_layers, "center_keys": True,
                                    "results": rows}, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()