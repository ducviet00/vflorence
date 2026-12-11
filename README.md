<p align="center">
  <picture>
    <img alt="vLLM" src="https://raw.githubusercontent.com/ducviet00/vflorence/main/assets/logo.png" width=80%>
  </picture>
</p>

A small CPU inference engine for **BART** and **Florence-2**. The code is easy to read, as in
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).

---

## Features

* **Fast offline CPU inference**: paged KV cache, continuous batching, greedy search, beam search, and sample decoding (`do_sample=True` with `temperature`, `top_k`, `top_p`, `min_p`; as in vLLM, `temperature=0` falls back to greedy and `top_k <= 0` turns `top_k` off).
* **Small codebase**: PyTorch and the [vllm-cpu-attention](https://github.com/ducviet00/vllm-cpu-attention) kernels only.
* **Two models, one engine**: BART for summaries, Florence-2 for vision-language tasks.
* **FP32, BF16, and FP16**: `torch.compile` with frozen weights (oneDNN / ACL) and SIMD/AMX paged attention.

## Installation

Install into your own project's venv (Python >= 3.12) with uv:

```bash
uv pip install git+https://github.com/ducviet00/vflorence.git
```

uv reads `[tool.uv.sources]` from `pyproject.toml`, so it takes CPU PyTorch from the
PyTorch CPU index and builds `vllm-cpu-attn` from git. Then
`from vflorence import LLM, Request, SamplingParams`.
To work on vflorence itself, run `uv pip install -e .` in a clone.

Plain `pip` and wheel installs ignore those sources: `vllm-cpu-attn` is not on PyPI, and
PyPI torch is the CUDA build. Install the two yourself first, then install vflorence
(or `dist/vflorence-*.whl` from `uv build --wheel --no-build-isolation`):

```bash
pip install torch==2.15.0 torchvision setuptools --index-url https://download.pytorch.org/whl/cpu
pip install --no-build-isolation git+https://github.com/ducviet00/vllm-cpu-attention.git
pip install --no-build-isolation git+https://github.com/ducviet00/vflorence.git
```

**On x86, use tcmalloc.** glibc malloc gives large freed buffers back to the OS. Thus each
Florence-2 vision forward causes the same page faults again. On Xeon (`c4-standard-8`),
tcmalloc makes the vision stage ~1.9x faster and increases end-to-end throughput by ~10%.
On Axion (aarch64), there is no measurable difference.

```bash
sudo apt-get install -y libgoogle-perftools4t64   # older Ubuntu/Debian: libgoogle-perftools4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4
```

## Quick Start

The `examples/` directory contains scripts that you can run. `LLM` has these parameters:
`dtype` (`torch.float32`, `torch.bfloat16`, or `torch.float16`), `max_num_seqs`, `compile` (default `True`; `LLM(...)` then compiles and warms up before it returns)
and `mm_cache_size`.

```python
from transformers import AutoTokenizer

from vflorence import LLM, Request, SamplingParams

tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
llm = LLM("facebook/bart-large-cnn")
request = Request(tokenizer("A car is parked in front of a building ...")["input_ids"])
outputs = llm.generate(request, SamplingParams(max_tokens=64, num_beams=4))
print(tokenizer.decode(outputs[0].completion_token_ids, skip_special_tokens=True))
```

If you do not set a `SamplingParams` field, the engine uses the value from the checkpoint's
`generation_config.json` (beams, `no_repeat_ngram_size`, length penalty, ...), as
`transformers` does. Set only the fields that you want to change.

Florence-2 uses an image and a task prompt. Use the processor to parse the answer:

```python
import torch
from PIL import Image
from transformers import AutoProcessor

from vflorence import LLM, Request, SamplingParams

processor = AutoProcessor.from_pretrained("florence-community/Florence-2-base")
llm = LLM(
    "florence-community/Florence-2-base", dtype=torch.bfloat16, max_decoder_len=256
)
image = Image.open("car.jpg")
inputs = processor(text="<OD>", images=image, return_tensors="pt")
outputs = llm.generate(
    Request(inputs["input_ids"][0].tolist(), inputs["pixel_values"][0]),
    SamplingParams(max_tokens=256, num_beams=3),
)
text = processor.tokenizer.decode(outputs[0].completion_token_ids)
parsed = processor.post_process_generation(text, task="<OD>", image_size=image.size)
```

## How It Works

```mermaid
sequenceDiagram
    participant U as User
    participant E as LLMEngine
    participant S as Scheduler
    participant B as BlockManager
    participant R as ModelRunner

    U->>E: generate(requests, sampling_params)
    loop for req in requests
        E->>S: add(Sequence)
    end
    loop while not is_finished()
        E->>S: schedule()
        S->>B: ensure_capacity(seq)
        B-->>S: copies (CoW block pairs)
        S-->>E: seqs, copies
        E->>R: run(seqs, copies)
        Note over R: _encode(fresh) -> paged encoder K/V<br/>_prepare(seqs, copies) + stage_cross<br/>decode_fn(input_ids, positions)<br/>_sample(seqs, logits)
        R-->>E: sample_out (tokens / beam top-k)
        E->>S: postprocess(seqs, sample_out)
        S->>B: fork(parent, child) / deallocate(seq)
        S-->>E: finished (request_id, RequestOut)
        loop for request_id, _ in finished
            E->>R: clear_request(request_id)
        end
    end
    E-->>U: list[RequestOut]
```

* **Paged KV cache.** Keys and values are in blocks of a fixed size. Beams share blocks.
  A beam copies a shared block only before it writes into that block.
* **Continuous batching.** A request can go into or out of the batch at each step.
* **No padding.** Each step feeds one token for each sequence. Attention reads only the
  cached length of each sequence. Thus mixed lengths do not waste compute.
* **Beam search.** Beam search uses the same cache. The engine ranks the beams by their
  score with the length penalty.
* **CPU attention.** Decoder self-attention and cross-attention call `vllm-cpu-attention`
  (`vllm_cpu_attn`) through opaque `torch.library.custom_op`s. Thus Inductor can compile
  the decoder, the LM head and the encoder with frozen weights.

## Benchmark

Machines (GCP):

* `c4a-standard-8` / `c4a-standard-16`: Arm Neoverse-V2, 8 / 16 physical cores.
* `c4-standard-8` / `c4-standard-16`: Intel Xeon 8581C, **4 / 8** physical cores, AMX.

Software: `torch 2.15.0+cpu`, `transformers 5.22.2`, `vllm-cpu-attn 0.1.0`, bf16 and fp16.
On the Xeon machines, the two backends use tcmalloc (`LD_PRELOAD`, see Installation).

Do not compare wall times between Arm and x86 directly. For the same vCPU count, the Xeon
machine has half the physical cores.

### Continuous batching

Script: `benchmarks/continuous_batching.py`.

* Workload: 128 Florence-2 requests, a maximum of 512 tokens each. The requests are
  32 COCO images x `<OD>`, `<CAPTION>`, `<DETAILED_CAPTION>`,
  `<REFERRING_EXPRESSION_SEGMENTATION>`, in random order.
* The two backends use the checkpoint's generation config (`no_repeat_ngram_size=3`, ...).
* vflorence keeps `--max-num-req` requests in the batch. When a request is complete,
  a new request immediately takes its slot.
* The multimodal cache of vflorence is on (the default) and is cleared before each run.
  Thus the vision encoder runs one time for each image: 32 misses, 96 hits.
* HF runs padded batches of the same size and encodes the image of each request.
  68-81% of its decoded positions are padding.
* With beam search, each request runs as 4 sequences. Thus 64 requests with beams=4
  decode 256 sequences in each step.

How to read the cells:

* Engine: vflorence's `--max-num-req`, and HF's padded batch size.
* Line 1: wall time, the median of 3 timed runs after 1 warmup. The vflorence row
  adds its speedup over HF.
* Line 2: generated tokens for each second of wall time.
* OOM: the kernel stopped the HF process on the 30 GB `c4-standard-8`.
* The vflorence Florence-2-large numbers on `c4-standard-16` are from 2026-11-12. They
  include the per-image vision tower and the max-autotune decode graph. All other cells
  are older than these two changes.

Florence-2-base, greedy (`bfloat16`):

| engine | c4a-standard-8 | c4-standard-8 | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|---:|---:|
| vflorence<br>max num req 8 | 27.4 s (**4.14x**)<br>493 tok/s | 26.2 s (**4.91x**)<br>502 tok/s | 20.7 s (**4.39x**)<br>644 tok/s | 15.2 s (**4.57x**)<br>886 tok/s |
| HF<br>batch size 8 | 113.6 s<br>118 tok/s | 128.8 s<br>106 tok/s | 90.9 s<br>148 tok/s | 69.5 s<br>196 tok/s |
| vflorence<br>max num req 16 | 25.0 s (**3.89x**)<br>539 tok/s | 21.9 s (**5.17x**)<br>610 tok/s | 17.7 s (**4.15x**)<br>768 tok/s | 12.5 s (**5.27x**)<br>1071 tok/s |
| HF<br>batch size 16 | 97.5 s<br>138 tok/s | 113.4 s<br>120 tok/s | 73.6 s<br>184 tok/s | 65.8 s<br>207 tok/s |
| vflorence<br>max num req 32 | 22.7 s (**3.95x**)<br>593 tok/s | 20.1 s (**5.81x**)<br>670 tok/s | 15.5 s (**4.07x**)<br>868 tok/s | 10.9 s (**6.37x**)<br>1216 tok/s |
| HF<br>batch size 32 | 89.8 s<br>150 tok/s | 117.0 s<br>116 tok/s | 63.2 s<br>213 tok/s | 69.6 s<br>195 tok/s |
| vflorence<br>max num req 64 | 23.2 s (**3.40x**)<br>582 tok/s | 19.3 s (**5.63x**)<br>694 tok/s | 15.3 s (**3.30x**)<br>883 tok/s | 10.3 s (**6.02x**)<br>1291 tok/s |
| HF<br>batch size 64 | 78.9 s<br>170 tok/s | 108.4 s<br>125 tok/s | 50.5 s<br>266 tok/s | 62.1 s<br>218 tok/s |

Florence-2-base, beams=4 (`bfloat16`):

| engine | c4a-standard-8 | c4-standard-8 | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|---:|---:|
| vflorence<br>max num req 8 | 41.6 s (**5.45x**)<br>328 tok/s | 37.0 s (**9.66x**)<br>372 tok/s | 31.2 s (**6.09x**)<br>439 tok/s | 21.3 s (**10.80x**)<br>655 tok/s |
| HF<br>batch size 8 | 226.6 s<br>61 tok/s | 357.8 s<br>38 tok/s | 190.2 s<br>73 tok/s | 230.4 s<br>58 tok/s |
| vflorence<br>max num req 16 | 35.9 s (**5.76x**)<br>379 tok/s | 32.3 s (**11.95x**)<br>425 tok/s | 25.0 s (**6.68x**)<br>543 tok/s | 18.3 s (**12.93x**)<br>743 tok/s |
| HF<br>batch size 16 | 207.2 s<br>66 tok/s | 386.6 s<br>35 tok/s | 166.9 s<br>81 tok/s | 237.2 s<br>57 tok/s |
| vflorence<br>max num req 32 | 33.5 s (**6.54x**)<br>407 tok/s | 30.3 s (**14.57x**)<br>451 tok/s | 22.8 s (**7.64x**)<br>597 tok/s | 17.2 s (**16.23x**)<br>786 tok/s |
| HF<br>batch size 32 | 219.0 s<br>62 tok/s | 441.9 s<br>31 tok/s | 174.1 s<br>78 tok/s | 278.6 s<br>49 tok/s |
| vflorence<br>max num req 64 | 32.5 s (**6.01x**)<br>419 tok/s | 29.2 s (**14.93x**)<br>471 tok/s | 21.5 s (**6.44x**)<br>629 tok/s | 16.4 s (**15.91x**)<br>835 tok/s |
| HF<br>batch size 64 | 195.6 s<br>70 tok/s | 435.4 s<br>31 tok/s | 138.7 s<br>98 tok/s | 260.6 s<br>52 tok/s |

Florence-2-large, greedy (`bfloat16`):

| engine | c4a-standard-8 | c4-standard-8 | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|---:|---:|
| vflorence<br>max num req 8 | 72.1 s (**4.06x**)<br>184 tok/s | 64.1 s (**4.31x**)<br>206 tok/s | 48.0 s (**4.08x**)<br>276 tok/s | 29.9 s (**5.07x**)<br>444 tok/s |
| HF<br>batch size 8 | 292.8 s<br>45 tok/s | 276.4 s<br>48 tok/s | 195.5 s<br>68 tok/s | 151.5 s<br>86 tok/s |
| vflorence<br>max num req 16 | 69.2 s (**4.12x**)<br>197 tok/s | 55.0 s (**4.76x**)<br>241 tok/s | 41.6 s (**4.07x**)<br>320 tok/s | 25.5 s (**5.49x**)<br>521 tok/s |
| HF<br>batch size 16 | 285.0 s<br>46 tok/s | 261.8 s<br>50 tok/s | 169.3 s<br>78 tok/s | 139.8 s<br>95 tok/s |
| vflorence<br>max num req 32 | 67.9 s (**3.94x**)<br>196 tok/s | 50.4 s (**5.36x**)<br>259 tok/s | 38.6 s (**3.84x**)<br>344 tok/s | 23.2 s (**6.17x**)<br>552 tok/s |
| HF<br>batch size 32 | 267.6 s<br>50 tok/s | 270.3 s<br>49 tok/s | 148.4 s<br>90 tok/s | 143.2 s<br>93 tok/s |
| vflorence<br>max num req 64 | 69.5 s (**3.61x**)<br>191 tok/s | 48.5 s<br>271 tok/s | 38.1 s (**3.41x**)<br>349 tok/s | 22.3 s (**6.05x**)<br>584 tok/s |
| HF<br>batch size 64 | 250.5 s<br>53 tok/s | OOM | 129.9 s<br>102 tok/s | 135.1 s<br>97 tok/s |

Florence-2-large, beams=4 (`bfloat16`):

| engine | c4a-standard-8 | c4-standard-8 | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|---:|---:|
| vflorence<br>max num req 8 | 107.2 s (**4.55x**)<br>121 tok/s | 84.5 s (**8.84x**)<br>149 tok/s | 63.9 s (**5.56x**)<br>201 tok/s | 40.9 s (**11.46x**)<br>308 tok/s |
| HF<br>batch size 8 | 488.1 s<br>26 tok/s | 746.8 s<br>17 tok/s | 354.9 s<br>36 tok/s | 468.6 s<br>28 tok/s |
| vflorence<br>max num req 16 | 93.9 s (**5.32x**)<br>136 tok/s | 76.9 s (**10.96x**)<br>166 tok/s | 54.8 s (**6.14x**)<br>234 tok/s | 37.5 s (**13.71x**)<br>336 tok/s |
| HF<br>batch size 16 | 499.5 s<br>25 tok/s | 842.8 s<br>16 tok/s | 336.3 s<br>38 tok/s | 514.8 s<br>25 tok/s |
| vflorence<br>max num req 32 | 87.0 s (**6.42x**)<br>148 tok/s | 73.1 s (**14.20x**)<br>173 tok/s | 51.5 s (**6.83x**)<br>249 tok/s | 35.3 s (**17.61x**)<br>362 tok/s |
| HF<br>batch size 32 | 558.9 s<br>23 tok/s | 1038.1 s<br>12 tok/s | 352.0 s<br>36 tok/s | 620.9 s<br>20 tok/s |
| vflorence<br>max num req 64 | 85.6 s (**6.22x**)<br>150 tok/s | 73.1 s<br>173 tok/s | 50.6 s (**6.76x**)<br>254 tok/s | 34.6 s (**18.16x**)<br>371 tok/s |
| HF<br>batch size 64 | 532.6 s<br>24 tok/s | OOM | 341.9 s<br>37 tok/s | 629.1 s<br>20 tok/s |

#### `float16` (16-vCPU, 2026-12-03)

On both `c4a-standard-16` (Neoverse-V2, no FP16 matrix unit) and `c4-standard-16`
(Xeon 8581C, AVX-512 FP16 without AMX-FP16), vision and encoder stages are 3–6x slower
in `float16` than `bfloat16` (for both `vflorence` and HF). `vflorence` still beats HF
by 3.3–10.4x in `float16`.

Florence-2-base, greedy (`float16`):

| engine | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|
| vflorence<br>max num req 8 | 53.2 s (**3.68x**)<br>248 tok/s | 31.7 s (**3.95x**)<br>428 tok/s |
| HF<br>batch size 8 | 195.9 s<br>70 tok/s | 125.0 s<br>109 tok/s |
| vflorence<br>max num req 16 | 50.4 s (**3.50x**)<br>270 tok/s | 28.7 s (**4.02x**)<br>474 tok/s |
| HF<br>batch size 16 | 176.3 s<br>77 tok/s | 115.3 s<br>118 tok/s |
| vflorence<br>max num req 32 | 48.1 s (**3.49x**)<br>284 tok/s | 26.8 s (**4.39x**)<br>505 tok/s |
| HF<br>batch size 32 | 167.8 s<br>81 tok/s | 117.8 s<br>115 tok/s |
| vflorence<br>max num req 64 | 46.3 s (**3.34x**)<br>294 tok/s | 28.5 s (**3.86x**)<br>475 tok/s |
| HF<br>batch size 64 | 155.0 s<br>88 tok/s | 110.3 s<br>123 tok/s |

Florence-2-base, beams=4 (`float16`):

| engine | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|
| vflorence<br>max num req 8 | 64.2 s (**4.87x**)<br>210 tok/s | 44.9 s (**6.81x**)<br>296 tok/s |
| HF<br>batch size 8 | 312.4 s<br>43 tok/s | 305.9 s<br>44 tok/s |
| vflorence<br>max num req 16 | 60.0 s (**5.00x**)<br>225 tok/s | 40.5 s (**7.98x**)<br>329 tok/s |
| HF<br>batch size 16 | 300.0 s<br>45 tok/s | 323.6 s<br>41 tok/s |
| vflorence<br>max num req 32 | 56.8 s (**5.56x**)<br>238 tok/s | 38.5 s (**10.44x**)<br>346 tok/s |
| HF<br>batch size 32 | 315.9 s<br>43 tok/s | 402.5 s<br>33 tok/s |
| vflorence<br>max num req 64 | 55.2 s (**5.48x**)<br>245 tok/s | 36.9 s (**10.14x**)<br>361 tok/s |
| HF<br>batch size 64 | 302.4 s<br>44 tok/s | 374.3 s<br>36 tok/s |

Florence-2-large, greedy (`float16` vs same-VM `bfloat16`):

| engine / dtype | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|
| vflorence `fp16`<br>max num req 8 | 122.7 s (**3.99x**)<br>109 tok/s | 92.0 s (**3.92x**)<br>144 tok/s |
| HF `fp16`<br>batch size 8 | 490.0 s<br>27 tok/s | 360.9 s<br>37 tok/s |
| vflorence `fp16`<br>max num req 16 | 116.6 s (**3.89x**)<br>112 tok/s | 82.3 s (**4.20x**)<br>160 tok/s |
| HF `fp16`<br>batch size 16 | 453.7 s<br>29 tok/s | 345.8 s<br>38 tok/s |
| vflorence `fp16`<br>max num req 32 | 113.1 s (**3.87x**)<br>116 tok/s | 79.8 s (**4.48x**)<br>166 tok/s |
| HF `fp16`<br>batch size 32 | 437.7 s<br>30 tok/s | 357.2 s<br>37 tok/s |
| vflorence `fp16`<br>max num req 64 | 109.8 s<br>119 tok/s | 80.3 s (**4.32x**)<br>165 tok/s |
| HF `fp16`<br>batch size 64 | —* | 346.6 s<br>38 tok/s |
| vflorence `bf16` (same VM)<br>max num req 8 / 16 / 32 / 64 | 46.8 / 40.0 / 36.1 / 35.4 s<br>283 / 332 / 367 / 376 tok/s | 36.6 / 31.7 / 28.7 / 27.2 s<br>362 / 419 / 462 / 488 tok/s |

\* On `c4a-standard-16`, HF `Florence-2-large fp16` at `batch=64` hits an ACL `Fallback<half, half, half>` cliff inside batched `Florence2VisionWindowAttention` (~2984 s on Repeat 1, ~27x slower than `vflorence`).

Florence-2-large, beams=4 (`vflorence`, `float16` vs same-VM `bfloat16`):

| engine / dtype | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|
| vflorence `fp16`<br>max num req 8 / 16 / 32 / 64 | 139.5 / 132.5 / 127.1 / 126.6 s<br>91 / 96 / 100 / 100 tok/s | 129.7 / 128.0 / 117.8 / 115.7 s<br>101 / 102 / 111 / 113 tok/s |
| vflorence `bf16` (same VM)<br>max num req 8 / 16 / 32 / 64 | 63.6 / 55.3 / 50.6 / 48.7 s<br>202 / 232 / 253 / 264 tok/s | 50.5 / 45.2 / 43.0 / 41.9 s<br>249 / 279 / 296 / 301 tok/s |

### Per stage

Script: `benchmarks/stage_latency.py`.

* Batch size: 8.
* Florence-2-base uses `<DETAILED_CAPTION>` (590 encoder tokens). BART-large-cnn uses
  512 encoder tokens.
* The multimodal cache is off. Thus the vision stage runs on each call.
* The decode step is the average of 128 steps with EOS suppressed.
* Each number is the median of 3 timed runs after 1 warmup.
* Each cell shows vflorence / HF (speedup).

`bfloat16`:

| stage | c4a-standard-8 | c4-standard-8 | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|---:|---:|
| Florence-2 vision | 2240 / 2412 ms (1.08x) | 1505 / 2582 ms (1.72x) | 1166 / 1176 ms (1.01x) | 703 / 1348 ms (1.92x) |
| Florence-2 encode | 268 / 280 ms (1.04x) | 160 / 185 ms (1.15x) | 144 / 145 ms (1.01x) | 81.1 / 90.1 ms (1.11x) |
| Florence-2 decode step, greedy | 6.79 / 11.64 ms (1.71x) | 7.69 / 13.14 ms (1.71x) | 6.16 / 9.93 ms (1.61x) | 4.52 / 7.31 ms (1.62x) |
| Florence-2 decode step, beams=4 | 13.0 / 25.3 ms (1.95x) | 13.4 / 45.4 ms (3.37x) | 11.6 / 22.0 ms (1.90x) | 7.36 / 28.45 ms (3.87x) |
| BART encode | 731 / 745 ms (1.02x) | 379 / 422 ms (1.11x) | 375 / 376 ms (1.00x) | 192 / 217 ms (1.13x) |
| BART decode step, greedy | 13.4 / 25.2 ms (1.88x) | 18.9 / 28.5 ms (1.50x) | 11.4 / 20.9 ms (1.83x) | 9.88 / 16.18 ms (1.64x) |
| BART decode step, beams=4 | 28.0 / 54.6 ms (1.95x) | 31.4 / 91.0 ms (2.90x) | 19.6 / 45.0 ms (2.30x) | 17.5 / 58.5 ms (3.34x) |

`float16` (plus Florence-2-large `bfloat16` on the same 16-vCPU VMs):

| stage | c4a-standard-16 | c4-standard-16 |
|---|---:|---:|
| Florence-2-base vision (`fp16`) | 5126 / 5915 ms (1.15x) | 2639 / 3138 ms (1.19x) |
| Florence-2-base encode (`fp16`) | 883 / 1247 ms (1.41x) | 382 / 383 ms (1.00x) |
| Florence-2-base decode step, greedy (`fp16`) | 5.63 / 13.02 ms (2.31x) | 7.19 / 13.39 ms (1.86x) |
| Florence-2-base decode step, beams=4 (`fp16`) | 11.49 / 29.95 ms (2.61x) | 16.11 / 37.30 ms (2.32x) |
| Florence-2-large vision (`fp16`) | 12469 / 16056 ms (1.29x) | 8886 / 10675 ms (1.20x) |
| Florence-2-large encode (`fp16`) | 2499 / 3782 ms (1.51x) | 1158 / 1294 ms (1.12x) |
| Florence-2-large decode step, greedy (`fp16`) | 10.54 / 27.97 ms (2.65x) | 17.03 / 24.97 ms (1.47x) |
| Florence-2-large decode step, beams=4 (`fp16`) | 22.30 / 67.92 ms (3.05x) | 33.20 / 87.65 ms (2.64x) |
| Florence-2-large vision (`bf16`) | 4011 / 3979 ms (0.99x) | 2098 / 3384 ms (1.61x) |
| Florence-2-large encode (`bf16`) | 474 / 446 ms (0.94x) | 256 / 280 ms (1.09x) |
| Florence-2-large decode step, greedy (`bf16`) | 11.72 / 20.86 ms (1.78x) | 9.56 / 18.33 ms (1.92x) |
| Florence-2-large decode step, beams=4 (`bf16`) | 21.95 / 47.47 ms (2.16x) | 17.95 / 66.54 ms (3.71x) |
| BART-large-cnn encode (`fp16`) | 1996 / 2980 ms (1.49x) | 970 / 1008 ms (1.04x) |
| BART-large-cnn decode step, greedy (`fp16`) | 11.22 / 28.62 ms (2.55x) | 16.39 / 23.31 ms (1.42x) |
| BART-large-cnn decode step, beams=4 (`fp16`) | 21.18 / 66.02 ms (3.12x) | 30.92 / 80.21 ms (2.59x) |

## Tests & Benchmarks

`uv run` installs the locked environment into `.venv` on first use.

```bash
uv run tests/test_parity.py            # vs transformers, tiny random BART
uv run tests/test_florence2.py         # vs transformers, tiny random Florence-2
uv run tests/test_beam.py              # beam candidate selection
uv run tests/test_logits_processor.py  # LogitsProcessor parity vs transformers
uv run tests/test_sampler.py           # sampler warper parity, statistics, and safety vs transformers
uv run tests/test_engine.py            # lifetime, cache budgets, validation, loading
uv run tests/test_benchmarks.py        # benchmark helpers
uv run tests/verify_parity.py          # real checkpoints (BART + Florence-2)

# one backend per run; run with --backend fast and --backend hf and compare
uv run -m benchmarks.stage_latency --backend fast  # Florence-2: vision / encode / decode-step ms
uv run -m benchmarks.stage_latency --backend fast --model facebook/bart-large-cnn
uv run -m benchmarks.continuous_batching --backend fast  # 128 mixed Florence-2 requests, 8 in flight (hf: padded batches of 8)
```
