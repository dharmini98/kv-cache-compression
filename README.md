# KV Cache Compression for LLMs

From-scratch PyTorch implementations of a few ways to reduce LLM KV cache memory, tested on Qwen2.5-0.5B-Instruct on a laptop CPU:

- **TurboQuant:** quantization, fewer bits per token
- **H2O / StreamingLLM:** eviction, keep only some tokens
- **PagedAttention:** block-based allocation with prefix sharing

I also combined PagedAttention and TurboQuant into one store.

## Results

Conversations that fit in a 1 GB KV budget (shared 256-token system prompt, ~1,050 tokens each):

| Strategy | Conversations | Wasted |
|---|---|---|
| Contiguous (reserve 2,048 tokens each) | 42 | 43.5% |
| Paged, 16-token blocks | 78 | 0.7% |
| Paged + shared prompt | 102 | 0.9% |
| Paged + shared prompt + TurboQuant 4-bit | 368 | 0.9% |

The combined version costs +5.7% perplexity.

| Method | Memory | Perplexity | Needle test |
|---|---|---|---|
| TurboQuant 4-bit | 3.4x smaller | +5-6% | 100% |
| H2O (25% budget) | fixed size | +22% | 10% |
| StreamingLLM (25% budget) | fixed size | +49% | 20% |
| PagedAttention | no waste, shared prompts | unchanged | 100% |

## Notes

**TurboQuant.** The first 4-bit run gave perplexity 260 (baseline 18.96). Qwen's keys are mostly a constant offset shared by all tokens, which swamps the part that matters. Two fixes brought it down to 19.92 (+5.1%):
- subtract the per-layer mean key before compressing;
- leave layer 0 uncompressed.

The real bit-packed store uses 14.2 MB instead of 48 MB at 4,096 tokens. A byte-aligned unpack path cut read time from 1,408 ms to 107 ms per token.

**H2O vs StreamingLLM.** H2O had better perplexity at every budget, but did worse on the needle test. It drops tokens that haven't been attended to yet, including the fact asked about later.

**PagedAttention.** Each conversation's cache is spread across blocks from a shared pool:
- a free list hands out the blocks, and each conversation's block table records which blocks it uses;
- conversations with the same system prompt share its blocks, tracked by reference counts;
- shared blocks are copied on write.

It gives identical output to the normal cache. The TurboQuant version subclasses the paged store and only changes the block contents. A block drops from 196,608 to 58,240 bytes.

## Layout

```
kvcompress/    turboquant, bitpack, packed_store, eviction, paged, paged_turboquant, caches, evaluation
experiments/   01-13, one script per experiment
tests/         unit tests
results/       JSON results
```

## Running

```
pip install -r requirements.txt
python tests/test_paged.py
python experiments/13_paged_turboquant.py
```

## Limitations

- One small model; perplexity and needle test only.
- The paged cache copies its blocks into one tensor for Hugging Face attention (vLLM uses a custom kernel).
- Timings are from a laptop CPU.

## Next

A small serving engine (request queue, admission control, continuous batching, latency metrics) and a demo page.

## References

- Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, ICLR 2026.
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS 2023.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024.
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- Merity et al., *Pointer Sentinel Mixture Models* (WikiText), 2016.