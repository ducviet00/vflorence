# AGENTS.md — vflorence handover

Guidance for AI agents (and humans) working on this repository.

## 1. What this is

`vflorence` is a **small, readable CPU inference engine for BART and Florence-2**,
in the spirit of nano-vllm. It implements only what matters for offline
encoder-decoder decoding on CPU:

- **Paged KV cache** with block reference counting and copy-on-write.
- **Continuous batching** (requests join/leave the running batch freely).
- **No padding** — attention is per-sequence, so variable-length prompts and
  batches waste no compute.
- **Greedy, beam search, and sample decoding** (`do_sample=True` with `temperature`, `top_k`, `top_p`, `min_p`, for both `num_beams=1` and `num_beams>1`; `temperature=0` falls back to greedy and `top_k <= 0` turns `top_k` off, as in vLLM) on top of the same paged cache.
- **FP32, BF16, and FP16** (`torch.float32`, `torch.bfloat16`, `torch.float16`).
- **Frozen `torch.compile` on CPU** paired with [`vllm-cpu-attention`](https://github.com/ducviet00/vllm-cpu-attention) (`vllm_cpu_attn`). One dynamic graph covers decoder + lm head and one the encoder; Inductor weight-freezing packs the GEMMs of the frozen graphs (§4 lists which) into oneDNN's blocked layouts (BF16 `avx512_core_bf16` / AMX on modern x86, ACL on aarch64), while decoder self- and cross-attention run through opaque `torch.library.custom_op`s backed by `vllm_cpu_attn`. On x86 BF16 the decode graph also compiles with `mode="max-autotune"` (Inductor's C++ GEMM template where it beats oneDNN).

The model (`vflorence/models/bart.py`) is a near-verbatim copy of the
HuggingFace BART reference; the attention kernels differ, and the attention
q/k/v projections are fused into one GEMM (`utils/loader` concatenates the HF
parts).

**Florence-2** (`vflorence/models/florence2.py`) reuses that paged BART as its
language model and pairs it with the DaViT vision encoder
(`Florence2VisionBackbone`) and `Florence2MultiModalProjector`, vendored in the
same `vflorence/models/florence2.py` (an optimized copy of the `transformers`
reference). Visual tokens are spliced into the encoder input at the `<image>`
placeholders; the decoder is unchanged.

### Non-goals / do not add without discussion

- **CPU only** (`float32`, `bfloat16`, and `float16`), **BART and Florence-2 only** (no CUDA).
- No quantization, prefix caching or chunked prefill.
- **Single external kernel**: [`vllm-cpu-attention`](https://github.com/ducviet00/vllm-cpu-attention) (`vllm_cpu_attn`), wrapped in `vflorence/layers/attention.py`. Do not add other external kernels or fallback backends without explicit approval.

## 2. Environment

- Python env: `.venv/bin/python` (Python >= 3.12, CPU PyTorch, `vllm-cpu-attn`, `transformers`, `safetensors`, `Pillow`, `xxhash`).
- Dev CPU: AMD Ryzen 7 7840H (Zen 4) — has `avx512_bf16`, **no** AMX, **no** `avx512_fp16` (`is_mkldnn_fp16_supported()` is False; `float16` works for unit tests, run `float16` benchmarks on GCP spot VMs). Do not run heavy full benchmarks on this laptop (smoke tests / unit tests only); run full benchmarks on disposable GCP spot VMs (`spot-bench-gcp` skill: `bench-start axion` for `c4a-standard-8` and `bench-start xeon` for `c4-standard-8`, then `bench-stop` immediately when done).
- Install in a Python 3.12+ venv (the package is `vflorence/`; without an install, `PYTHONPATH=.` from the repo root works too):
  ```bash
  uv pip install -e .   # [tool.uv.sources]: CPU torch index + vllm-cpu-attn from git
  ```

## 3. Layout

Mirrors nano-vllm's package layout (`engine/`, `layers/`, `models/`, `utils/`).

```
vflorence/
  __init__.py          package exports (LLM, Request, RequestOut, SamplingParams)
  config.py            Config (engine hyperparameters + HF/text/generation configs)
  llm.py               LLM facade (subclass of LLMEngine)
  sampling_params.py   SamplingParams (greedy, beam search, and sampling)
  engine/
    sequence.py        Sequence
    block_manager.py   paged blocks: allocate / fork / copy-on-write / free
    scheduler.py       continuous batching
    model_runner.py    model weights, batching, KV cache, encoder caching, forward
    llm_engine.py      LLMEngine, Request, RequestOut: step loop, greedy, sampling, beam search
  layers/
    attention.py       vllm_cpu_attn custom ops (decoder self/cross attention + staging)
    logits_processor.py  pure-torch LogitsProcessor (built once per generate)
    sampler.py         fast CPU warpers (temperature/top_k/top_p/min_p) + multinomial / beam sampling
  models/
    bart.py            BART model (encoder / decoder / cross-attn)
    florence2.py       Florence-2 (vendored DaViT + projector + BART LM)
  utils/
    context.py         per-step Context read by the attention custom ops
    loader.py          HF checkpoint -> model weights (concatenates fused q/k/v)
examples/summarize.py
examples/florence2.py
benchmarks/stage_latency.py        per-stage ms vs HF (vision / encode / decode step)
benchmarks/continuous_batching.py  mixed-length Florence-2 workload vs HF padded batches
benchmarks/utils.py                shared image loader and timer
tests/verify_parity.py             real-checkpoint parity vs HF
tests/test_parity.py
tests/test_florence2.py
tests/test_beam.py
tests/test_engine.py
tests/test_benchmarks.py
tests/test_logits_processor.py
tests/test_sampler.py
```

## 4. How a step works

```
Scheduler.schedule()              # admit waiting up to max_num_seqs; return ALL running
ModelRunner.run(seqs)
    fresh = [seq for seq in seqs if seq.num_cached_tokens == 0]
    _encode(fresh)                # batched encoder (grouped by length/image shape) -> paged cross-attn K/V
                                  #   vision encoder runs only on mm_cache misses
    _prepare(seqs)                # input_ids/positions/slot_mapping/self_metadata; ensure blocks/CoW
    set_context(...)              # Context: context_lens, block_tables, slot_mapping,
                                  #   query_start_loc, self_metadata, isa, cross_staged
    decoder forward               # compiled decoder + lm_head; custom ops call vllm_cpu_attn
LLMEngine.step()                  # argmax (greedy) or beam-expand; append; free finished
```

`ModelRunner.__init__` ends with `_warmup()` when `Config.compile` is set (as
vLLM does at startup): it runs one decode step of dummy requests at batch 1 and
batch 2, so every graph is compiled before the first `generate`. A Florence-2
engine warms up image requests of the preprocessor's `crop_size` only; text-only
prompts and other image shapes still compile on first use (and without a usable
`preprocessor_config.json` it warms up text-only instead). The warmup builds
graphs a workload may never hit (batch-1 decode under beam search, batch >= 2
encode when prompts never share a length), each with its packed copy if frozen.

**Which graphs are frozen.** Freezing packs the weights into oneDNN's layout,
and every frozen graph keeps its own packed copy; an unfrozen graph runs on the
model's plain weights and adds none. Batch 1 is always its own graph (Dynamo's
0/1 specialization). The rule (`ModelRunner._inductor_ctx`):

| Graph | bf16 x86 | bf16 aarch64 | fp16 (both) | fp32 (both) |
|---|---|---|---|---|
| Decode, batch 1 | frozen + max-autotune | unfrozen | frozen | unfrozen |
| Decode, batch >= 2 | frozen + max-autotune | frozen | frozen | frozen |
| Encode, any batch | frozen | frozen | frozen | unfrozen |
| Vision tower | frozen | frozen | frozen | frozen |

Why (2026-11-13, Xeon 8581C `c4-standard-8` and Axion `c4a-standard-8`, frozen
-> unfrozen; full tables in `TORCH_COMPILE_FREEZING.md` §6.3):

- Batch-1 decode: level on x86 fp32 (20.1 -> 19.2 ms/step, Florence-2-large);
  on aarch64 a plain weight is the fast path for one row (fp32 12.0 -> 8.0,
  bf16 9.3 -> 6.4, bart-large-cnn).
- fp32 encode: 7% faster to 8% slower at batch 1, within 0-4% at batch 8.
- fp32 batch >= 2 decode stays frozen: unfrozen is ~55% slower on x86 and ~20%
  on aarch64.
- x86 bf16 stays frozen: unfrozen batch 1 is 13-37% slower (decode 11.7 -> 13.3
  ms/step, encode 73 -> 86 ms), and max-autotune only helps a frozen graph.
- fp16 stays frozen on every graph on both arches (2026-12-03, `c4-standard-16`
  Xeon 8581C and `c4a-standard-16` Axion): unfrozen batch-1 decode is 17-18x
  slower on aarch64 (143.7 vs 8.39 ms/step on Florence-2-large; 149.6 vs 8.17
  ms/step on bart-large-cnn) and ~2x slower on x86 (15.9 vs 7.86 ms/step);
  unfrozen vision, encode, and batch-8 decode are slower too. `max-autotune`
  on x86 fp16 decode was 4-24% slower than default frozen oneDNN (8.44 vs 7.86
  ms batch 1, 20.60 vs 17.01 ms batch 8 on Florence-2-large; 20.08 vs 16.25 ms
  batch 8 on bart-large-cnn), so `autotune` stays x86 bf16 only.
- The tower stays frozen: one image (how the engine always runs it) is 16%
  slower unfrozen on x86 fp32.
- Memory after warmup, bart-large-cnn fp32 on the dev laptop: about 5.5 GB with
  every graph frozen (the RSS at which it was OOM-killed) against 3.3 GB with
  this rule.
- One grad mode: `ModelRunner.run` is `torch.inference_mode()`, because Dynamo
  guards on the mode. Under `no_grad` the `step()` API recompiled every graph
  that `generate()` and the warmup had built (a second set of packed copies).

`LLMEngine.run()` loops `step()` until `is_finished()`.
`LLMEngine.generate(requests, params)` is the offline entrypoint: it adds the
whole batch under a single `SamplingParams` and runs to completion.
Every `SamplingParams` field defaults to `None` = "use the checkpoint's
`generation_config.json`" (`LLMEngine._sampling_params`, filled in by
`add_request`), as in `transformers`' `generate()`; callers set only what they
override.

`ModelRunner._sample` runs `log_softmax` (beams only) and the logits processor
once over the whole batch, with histories left-padded by -1 and true lengths
passed in, so sequences of different decoder lengths share one call.
When `do_sample=False`, single-beam takes `argmax` and `_beam_search` runs one
`topk` per row over the vocab, adds each beam's `cum_logprob` to those
survivors only, and merges each request's rows in Python.
When `do_sample=True`, `layers/sampler.py` applies HF's sampling warpers
(`temperature`, `top_k`, `top_p`, `min_p`) in compact candidate space whenever
possible, sampling via in-place `cumsum_` + `searchsorted` (`num_beams=1`),
batched Gumbel-Top-K (`num_beams>1`, compact), or a per-request 2-level
hierarchical block sampler (`num_beams>1`, full-vocab).
`Scheduler._postprocess_beam` forks the surviving candidates.

`models/bart.py` uses `F.scaled_dot_product_attention` for `BartEncoderSelfAttention`
(dense, no cache) and calls the opaque `decoder_self_attention` and
`decoder_cross_attention` custom ops from `layers/attention.py`. Before the
decoder forward, `ModelRunner.run` points the step's sequences at their pages of
each layer's encoder K/V pool (`attention.stage_cross` -> `Context.cross_staged`); the opaque
cross-attention op reads that per-step state at call time so it stays out of the
compiled graph.

## 5. Core invariants (read before changing anything)

1. **Token bookkeeping.** `Sequence.token_ids` = decoder prompt + generated
   tokens. `num_cached_tokens` = how many of them have K/V in the paged cache.
   The tokens fed next step are `token_ids[num_cached_tokens:]`. After
   `_prepare`, `num_cached_tokens == len(token_ids)`; a token is then
   appended, so between steps there is exactly one uncached token. **Every step
   feeds exactly one token per sequence.**
2. **Positions** are absolute indices into `token_ids` (0-based).
   `BartLearnedPositionalEmbedding` adds the `+2` BART offset internally.
3. **Paged KV cache.** Shape `[num_blocks, num_heads, block_size, head_dim]`
   with internal layout determined by the selected ISA (`vec` / `amx` on x86,
   `neon` on arm64) and `block_size` (32 on x86, 16 on arm64; must be a
   multiple of 16). `head_dim` must be in `{32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512}`.
   Both KV pools are allocated once and never grow: `num_blocks` defaults to
   `max_num_seqs * ceil(Config.max_decoder_len / block_size)` (`max_decoder_len`
   defaults to the generation config's max tokens; a request needs
   `max_tokens <= max_decoder_len`, as the last generated token is never fed).
4. **Cross-attention pool.** Each `BartDecoderCrossAttention` holds a paged
   encoder K/V pool `k_cache` / `v_cache`
   (`[num_cross_blocks, num_heads, block_size, head_dim]`), fixed at
   `max_num_seqs * ceil(Config.max_encoder_len / block_size)` pages
   (`max_encoder_len` defaults to `image_seq_length` + 64 text tokens from
   `preprocessor_config.json`, i.e. 641 for Florence-2, else
   `max_position_embeddings`; both length defaults round up to whole blocks,
   so 672 on x86; longer prompts are rejected). `_encode` writes a
   request's K/V once into pages from `ModelRunner._cross_free` and records
   `_cross_pages[request_id] = (pages, enc_len)`; all beams of a request share
   them and `ModelRunner.clear_request` returns them. `stage_cross` copies
   nothing: it builds the step's block table and scheduler metadata, memoized on
   `ModelRunner._cross_staged` keyed by `tuple(request_ids)`.
5. **Beam search = sequences + block sharing.** Every beam is an ordinary
   `Sequence` with the request's `request_id`. `BlockManager.fork` shares the
   parent's blocks (`refcount++`); `BlockManager.ensure_capacity` copy-on-writes
   any block that will be written while shared (it returns the `(src, dst)` pair;
   `ModelRunner._copy_blocks` copies all of a step's pairs at once). Children are created **before**
   parents are freed.
6. **Multimodal cache.** `ModelRunner.mm_cache` is an LRU (`Config.mm_cache_size`
   entries, 0 disables) of `Sequence.mm_hash -> image_embeds` (vision tower +
   projector output), kept across `generate` calls; `mm_cache_hits` /
   `mm_cache_misses` count lookups. `mm_hash` is the xxh3_128 of `pixel_values`
   (~0.1 ms for 768x768 fp32; not cryptographic); the processor still runs every time (~2.5 ms).
7. **Scheduling.** `Scheduler.schedule()` returns *all* running sequences each
   step, so a request's beams are never split. Keep `max_num_seqs >= num_beams`.
8. **Global context.** `utils/context.set_context(...)` is called once per
   forward; it builds the step's `Context` and attention custom ops read it via
   `get_context()`. It is not thread-safe and assumes a single in-flight
   forward.

## 6. Running things

```bash
P=.venv/bin/python
export HF_HUB_OFFLINE=1

# unit / parity tests
PYTHONPATH=. $P tests/test_parity.py
PYTHONPATH=. $P tests/test_florence2.py
PYTHONPATH=. $P tests/test_beam.py
PYTHONPATH=. $P tests/test_logits_processor.py
PYTHONPATH=. $P tests/test_sampler.py
PYTHONPATH=. $P tests/test_engine.py
PYTHONPATH=. $P tests/test_benchmarks.py

# real-checkpoint parity (fp32 exact; bf16/fp16 same length)
PYTHONPATH=. $P tests/verify_parity.py --dtype bfloat16
PYTHONPATH=. $P tests/verify_parity.py --dtype float16
TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONPATH=. $P tests/verify_parity.py --dtype float32

# examples
PYTHONPATH=. $P examples/summarize.py
PYTHONPATH=. $P examples/florence2.py

# benchmarks (run on GCP spot VMs via spot-bench-gcp, not on the dev laptop)
# one backend per run: repeat each with --backend hf
PYTHONPATH=. $P benchmarks/stage_latency.py --backend fast
PYTHONPATH=. $P benchmarks/stage_latency.py --backend fast --model facebook/bart-large-cnn --enc-len 512
PYTHONPATH=. $P benchmarks/continuous_batching.py --backend fast --beamsearch 1   # and 4; --mm-cache-size 0 disables the image cache
```

## 7. Known issues

- **Florence-2-large needs `no_repeat_ngram_size=3` (checkpoint behaviour, not an engine bug).**
  With greedy decoding and `no_repeat_ngram_size=0`, `florence-community/Florence-2-large`
  repeats `<s>` until `max_tokens` on most `<OD>` / `<OCR>` /
  `<REFERRING_EXPRESSION_SEGMENTATION>` requests: after the forced `<s>` its top
  token is `<s>` again, with the same logits every step. HF does the same in bf16
  and fp32 (`<OD>` on COCO `000000002153.jpg`); the checkpoint's default
  `no_repeat_ngram_size=3` breaks the loop. `SamplingParams` now inherits it (the
  benchmarks used to force 0 on both backends), so do not override it to 0 for
  this model. With 3, fast and HF agree on 128 requests (bf16, `c4a-standard-8`,
  2026-11-11): no `<s>` loops, 95/128 rows identical, the rest bf16 near-tie
  drift. The README benchmark numbers (re-run 2026-11-11) use the checkpoint's
  generation config on both backends.
