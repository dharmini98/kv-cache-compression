# KV Cache Compression for LLMs

Comparing ways to shrink an LLM's KV cache (its memory of earlier tokens), implemented from scratch in PyTorch and evaluated on Qwen2.5-0.5B-Instruct. The project covers the algorithm, the accuracy impact, real bit-packed storage, and the speed cost, with every number measured.

Status: TurboQuant (quantization) complete. H2O and StreamingLLM (token eviction) planned.

Headline result

TurboQuant at 4 bits, with two fixes for Qwen's keys, makes the KV cache 3.4x smaller (measured) for a 5% perplexity cost:

Setting	Bits / number	Cache size vs 16-bit	Perplexity (WikiText-2)	Change
No compression	16	1.0x	18.96	-
TurboQuant 4-bit	4.74	3.4x smaller	19.92	+5.1%
TurboQuant 3-bit	3.78	4.2x smaller	23.82	+25.7%
TurboQuant 2-bit	2.82	5.7x smaller	53.88	+184.2%

4 bits is the sweet spot: going lower adds little extra saving while accuracy damage explodes.

Why the KV cache matters

When an LLM reads or writes text, every layer stores a key and a value vector for every token, so the model does not recompute the past. This cache grows linearly with text length. For Qwen2.5-0.5B it is 12 KB per token in 16-bit (24 layers x 2 KV heads x 64 numbers x 2 for keys and values); for a 4,096-token text that is 48 MB, and for large models with long contexts it reaches tens of gigabytes. Compressing it lets the same hardware handle longer texts or more users.

Methods
Method	Family	How it saves memory	Status
TurboQuant (Google, ICLR 2026)	Quantization	Keeps every token, stores each with fewer bits	Done
H2O (Heavy-Hitter Oracle, NeurIPS 2023)	Eviction	Keeps only the most-attended tokens plus recent ones	Planned
StreamingLLM (ICLR 2024)	Eviction	Keeps the first few tokens plus a window of recent ones	Planned
How TurboQuant compression works here

When the model adds keys and values for a layer, PackedKVStore:

centers the keys (removes the part shared by all tokens);
runs TurboQuant: normalize, apply a fixed random rotation, round each number with an optimal Lloyd-Max table -> small integer codes plus one norm per vector;
bit-packs the codes tightly (4-bit: two codes per byte);
files them under the right layer as a new block;
keeps layer 0 uncompressed, because it is fragile.

Reading reverses the steps: unpack -> decompress -> add the shared part back -> join the blocks.

What I found

1. Plain TurboQuant breaks on Qwen's keys. At 4 bits, perplexity jumped from 18.96 to 260. Compressing only the values cost +0.4%; compressing only the keys cost +1,360%.

2. Root cause: Qwen's keys are almost all a constant shared by every token. Per-layer statistics showed an "offset share" of 0.99-1.00 in several layers, key outliers up to 219, and the outliers sitting in the slowest-rotating RoPE channels, where Qwen's key bias survives position encoding. TurboQuant's error scales with the whole vector, which is dominated by this shared part, so it drowns the small token-specific part that attention actually uses.

3. Fix 1, centering: subtract the per-layer mean key before compressing, add it back after. 4-bit perplexity: 260 -> 29.7.

4. Fix 2, protect one layer: compressing one layer at a time showed layer 0 alone caused +24.9%, every other layer at most +0.7%. Keeping layer 0 uncompressed costs ~2 MB at 4,096 tokens (14% of the compressed cache). 4-bit perplexity: 29.7 -> 19.9.

4-bit TurboQuant	Perplexity
Plain	260.38
+ centered keys	29.66
+ layer 0 protected	19.92
Real memory, measured

Accuracy is measured with compress-then-decompress inside the cache. Separately, PackedKVStore keeps the real compressed form (bit-packed codes + float16 norms) and counts the bytes it actually holds, on Qwen's real KV cache:

Tokens	Bits	16-bit cache	Stored	Measured	Calculated
4,096	4	48.00 MB	14.22 MB	3.37x	3.38x
4,096	3	48.00 MB	11.35 MB	4.23x	4.23x
4,096	2	48.00 MB	8.47 MB	5.66x	5.67x

Measured matches calculated; the tiny gap is the stored key means.

Speed: profiling and optimization

Stored compressed, the cache must be unpacked and decompressed whenever attention reads it, so every new token decodes the whole cache. Profiling at 4 bits showed unpacking was 60-89% of read time: the general bit unpacker expands every byte into 8 int32 values (32x temporary data). A fast path for byte-aligned widths (4-bit: byte & 0xF, byte >> 4) produces byte-identical output:

At 4,096 tokens, per new token	Before	After
Read (unpack + decompress)	1,408 ms	107 ms
Of which unpack	1,255 ms	41.5 ms
Extra time vs the model's own step	+283%	+90%

The bottleneck has now moved to TurboQuant's inverse rotation. Times are from a laptop CPU and vary between runs; the ratios are the reliable part.

Engineering highlights
Modular design: the math (turboquant.py), the byte-level tool (bitpack.py) and the storage system (packed_store.py) are separate and tested independently; the cache takes a compressor object, so methods can be swapped.
Bit packing and binary encoding, with a general path for any width and a specialized fast path for the common case, tested byte for byte against each other.
Data structures: per-layer append-only block lists (O(1) append, O(T) read); a set for O(1) per-layer policy checks; polymorphic compressed and raw blocks.
Measure, don't guess: keys-vs-values tests, per-layer statistics and per-layer sensitivity located the problem before any fix; profiling located the speed bottleneck.
Fail-fast safety checks so a silent bug cannot report fake results, and a sanity check that reproduces the baseline in every run.
Honest metrics: memory counts norms, protected layers and uncompressed parts; measured memory checked against the formula.
Project structure
kvcompress/
  turboquant.py     TurboQuant (MSE): Lloyd-Max levels, random rotation, compress/decompress
  bitpack.py        bit packing: general path + fast byte-aligned path
  packed_store.py   real compressed KV storage with byte-accurate memory accounting
  caches.py         Hugging Face cache that applies TurboQuant (accuracy experiments)
  evaluation.py     shared model loading, WikiText-2 loading and perplexity
experiments/
  01_explore_model.py         inspect Qwen's architecture and KV cache
  02_baseline.py              baseline perplexity and KV cache size
  03_turboquant_perplexity.py perplexity with TurboQuant (bits, keys/values, centering, skipped layers)
  04_inspect_kv_stats.py      per-layer key/value statistics
  05_layer_sensitivity.py     compress one layer at a time
  06_real_memory.py           measured memory of the packed store
  07_benchmark_speed.py       time per new token: write, read, unpack, decompress
tests/                        unit tests (TurboQuant vs the paper, bit packing, packed store)
results/                      JSON results of every experiment
How to run
pip install -r requirements.txt

python tests/test_turboquant.py
python tests/test_bitpack.py
python tests/test_packed_store.py

python experiments/02_baseline.py
python experiments/03_turboquant_perplexity.py --bits 4 3 2 --target both --center-keys --skip-layers 0
python experiments/05_layer_sensitivity.py
python experiments/06_real_memory.py
python experiments/07_benchmark_speed.py

Runs on a laptop CPU (no GPU needed). The model (~1 GB) and WikiText-2 download automatically on first run.

Limitations
One small model (Qwen2.5-0.5B), evaluated with perplexity only so far.
Accuracy uses compress-then-decompress; real storage is measured separately and shown to match.
Unpacking and decompressing run as separate Python-level steps; production systems fuse them into the attention kernel.
Speed measured on a laptop CPU with noticeable run-to-run variation.
Next steps
H2O and StreamingLLM: token eviction, compared with TurboQuant at equal memory.
More tests: needle-in-a-haystack, GSM8K.
Rotate the query once instead of un-rotating every stored key and value (O(d^2) per step instead of O(T x d^2)).
A fused GPU kernel that attends directly over packed codes.

## References
Zandieh et al., TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate, ICLR 2026.
Zhang et al., H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models, NeurIPS 2023.
Xiao et al., Efficient Streaming Language Models with Attention Sinks, ICLR 2024.
Merity et al., Pointer Sentinel Mixture Models (WikiText), 2016.