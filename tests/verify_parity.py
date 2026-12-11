"""Token-by-token parity vs HuggingFace on the real checkpoints (bf16 + fp16 + fp32).

For a fair speed comparison both engines must do the same work: same input,
same dtype, same number of output tokens.  This script checks the strongest
form of that on ``facebook/bart-large-cnn`` and
``florence-community/Florence-2-base``: greedy (and beam) output compared
element-by-element against ``generate``.

BART uses fixed-length decoding (EOS suppressed) so both engines emit exactly
``--max-tokens`` tokens.  Florence-2 uses neutral decoding and stops at EOS.

    PYTHONPATH=. python tests/verify_parity.py
    PYTHONPATH=. python tests/verify_parity.py --dtype float32
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch

from vflorence import LLM, Request, SamplingParams

BART = "facebook/bart-large-cnn"
FLORENCE = "florence-community/Florence-2-base"
IMAGE = "/tmp/vflorence/florence2_bench.jpg"
IMAGE_URL = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"


def load_image():
    import urllib.request

    from PIL import Image

    if not os.path.exists(IMAGE):
        os.makedirs(os.path.dirname(IMAGE), exist_ok=True)
        urllib.request.urlretrieve(IMAGE_URL, IMAGE)
    return Image.open(IMAGE).convert("RGB")


BART_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    (
        "Scientists at the university announced on Monday that they had "
        "discovered a new species of butterfly in the Amazon rainforest. The "
        "insect has bright blue wings and a wingspan of nearly ten centimetres."
    ),
    "The stock market rose sharply on Tuesday after the central bank kept rates unchanged.",
]

FLORENCE_PROMPTS = ["<CAPTION>", "<OD>", "<REFERRING_EXPRESSION_SEGMENTATION>the car"]


def _check_tokens(a, b, dtype):
    if a == b:
        return "OK"
    n = min(len(a), len(b))
    first = next((i for i in range(n) if a[i] != b[i]), n)
    message = f"len {len(a)} vs {len(b)}, first diff at {first}"
    assert len(a) == len(b), message
    assert dtype != torch.float32, message
    label = {torch.bfloat16: "BF16", torch.float16: "FP16"}.get(dtype, str(dtype))
    return f"{label} token differences ({message})"


def bart(dtype, beams, max_tokens, do_sample=False):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    llm = LLM(
        BART,
        max_num_seqs=len(BART_TEXTS) * beams,
        max_decoder_len=max_tokens,
        dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(BART)
    requests = [Request(tokenizer(t, truncation=True)["input_ids"]) for t in BART_TEXTS]

    if do_sample:
        if beams == 1:
            hf = AutoModelForSeq2SeqLM.from_pretrained(BART, dtype=dtype).eval()
            greedy_sample = SamplingParams(
                max_tokens=max_tokens,
                num_beams=1,
                do_sample=True,
                top_k=1,
                top_p=1.0,
                min_length=max_tokens + 1,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
            )
            ours = [
                o.completion_token_ids
                for o in llm.generate(requests, sampling_params=greedy_sample)
            ]
            enc = tokenizer(BART_TEXTS, return_tensors="pt", padding=True)
            with torch.no_grad():
                ref = hf.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    min_new_tokens=max_tokens,
                    num_beams=1,
                    do_sample=False,
                    length_penalty=2.0,
                    no_repeat_ngram_size=3,
                )
            ref = [row.tolist()[1:] for row in ref]
            for i, (a, b) in enumerate(zip(ours, ref)):
                print(f"[{_check_tokens(a, b, dtype)}] bart do_sample top_k=1 seq={i}")

        sample_params = SamplingParams(
            max_tokens=max_tokens,
            num_beams=beams,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            min_p=0.05,
            min_length=max_tokens + 1,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
        )
        torch.manual_seed(0)
        run_a = [
            o.completion_token_ids
            for o in llm.generate(requests, sampling_params=sample_params)
        ]
        torch.manual_seed(0)
        run_b = [
            o.completion_token_ids
            for o in llm.generate(requests, sampling_params=sample_params)
        ]
        assert run_a == run_b, "seeded do_sample run was not deterministic"
        assert all(len(toks) == max_tokens for toks in run_a)
        torch.manual_seed(1)
        run_c = [
            o.completion_token_ids
            for o in llm.generate(requests, sampling_params=sample_params)
        ]
        assert run_c != run_a, "different seeds produced identical BART samples"
        print(f"[OK] bart do_sample beams={beams} deterministic + diverse")
        return

    hf = AutoModelForSeq2SeqLM.from_pretrained(BART, dtype=dtype).eval()

    params = SamplingParams(
        max_tokens=max_tokens,
        num_beams=beams,
        min_length=max_tokens + 1,  # EOS suppressed: exactly max_tokens
        length_penalty=2.0,
        no_repeat_ngram_size=3,
    )
    ours = [
        o.completion_token_ids for o in llm.generate(requests, sampling_params=params)
    ]

    enc = tokenizer(BART_TEXTS, return_tensors="pt", padding=True)
    with torch.no_grad():
        ref = hf.generate(
            **enc,
            max_new_tokens=max_tokens,
            min_new_tokens=max_tokens,
            num_beams=beams,
            do_sample=False,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
        )
    ref = [row.tolist()[1:] for row in ref]  # drop decoder-start
    assert len(ours) == len(ref), (len(ours), len(ref))
    for i, (a, b) in enumerate(zip(ours, ref)):
        print(f"[{_check_tokens(a, b, dtype)}] bart beams={beams} seq={i}")


def florence(dtype, beams, max_tokens, do_sample=False):
    from transformers import AutoProcessor
    from transformers import Florence2ForConditionalGeneration as HFFlorence2

    image = load_image()
    llm = LLM(
        FLORENCE,
        max_num_seqs=len(FLORENCE_PROMPTS) * beams,
        max_decoder_len=max_tokens,
        dtype=dtype,
    )
    processor = AutoProcessor.from_pretrained(FLORENCE)

    requests = []
    for prompt in FLORENCE_PROMPTS:
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        requests.append(
            Request(inputs["input_ids"][0].tolist(), inputs["pixel_values"][0])
        )

    if do_sample:
        if beams == 1:
            hf = HFFlorence2.from_pretrained(FLORENCE, dtype=dtype).eval()
            greedy_sample = SamplingParams(
                max_tokens=max_tokens,
                num_beams=1,
                do_sample=True,
                top_k=1,
                top_p=1.0,
                eos_token_id=llm.eos_token_id,
            )
            ours = [
                o.completion_token_ids for o in llm.generate(requests, greedy_sample)
            ]
            inputs = processor(
                text=FLORENCE_PROMPTS,
                images=[image] * len(FLORENCE_PROMPTS),
                padding=True,
                return_tensors="pt",
            )
            pad = processor.tokenizer.pad_token_id
            with torch.no_grad():
                out = hf.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    num_beams=1,
                    do_sample=False,
                )
            ref = []
            for row in out:
                toks = row.tolist()[1:]
                while toks and toks[-1] == pad:
                    toks.pop()
                ref.append(toks)
            for i, (a, b) in enumerate(zip(ours, ref)):
                print(
                    f"[{_check_tokens(a, b, dtype)}] florence do_sample top_k=1 seq={i}"
                )

        sample_params = SamplingParams(
            max_tokens=max_tokens,
            num_beams=beams,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            min_p=0.05,
            eos_token_id=llm.eos_token_id,
        )
        torch.manual_seed(0)
        run_a = [o.completion_token_ids for o in llm.generate(requests, sample_params)]
        torch.manual_seed(0)
        run_b = [o.completion_token_ids for o in llm.generate(requests, sample_params)]
        assert run_a == run_b, "seeded Florence-2 do_sample run was not deterministic"
        assert all(len(toks) > 0 for toks in run_a)
        print(f"[OK] florence do_sample beams={beams} deterministic")
        return

    hf = HFFlorence2.from_pretrained(FLORENCE, dtype=dtype).eval()

    params = SamplingParams(
        max_tokens=max_tokens,
        num_beams=beams,
        eos_token_id=llm.eos_token_id,
    )
    ours = [o.completion_token_ids for o in llm.generate(requests, params)]

    inputs = processor(
        text=FLORENCE_PROMPTS,
        images=[image] * len(FLORENCE_PROMPTS),
        padding=True,
        return_tensors="pt",
    )
    pad = processor.tokenizer.pad_token_id
    with torch.no_grad():
        out = hf.generate(
            **inputs,
            max_new_tokens=max_tokens,
            num_beams=beams,
            # Everything else is the checkpoint's generation config, as in vflorence.
            do_sample=False,
        )
    ref = []
    for row in out:
        toks = row.tolist()[1:]
        while toks and toks[-1] == pad:
            toks.pop()
        ref.append(toks)
    assert len(ours) == len(ref), (len(ours), len(ref))
    for i, (a, b) in enumerate(zip(ours, ref)):
        print(f"[{_check_tokens(a, b, dtype)}] florence beams={beams} seq={i}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"]
    )
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--kind", default=None, help=argparse.SUPPRESS)  # internal
    ap.add_argument("--beams", type=int, default=0, help=argparse.SUPPRESS)  # internal
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    if args.kind is None:
        # One subprocess per (model, beam) phase: the fp32 engine + reference
        # + frozen weight copies only fit an 11 GB box one phase at a time.
        phases = [("bart", b) for b in (1, 4)] + [("florence", b) for b in (1, 3)]
        for kind, beams in phases:
            cmd = [
                sys.executable,
                __file__,
                f"--dtype={args.dtype}",
                f"--max-tokens={args.max_tokens}",
                f"--kind={kind}",
                f"--beams={beams}",
                *(["--do-sample"] if args.do_sample else []),
            ]
            env = dict(
                os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(__file__))
            )
            if subprocess.run(cmd, check=False, env=env).returncode:
                raise SystemExit(f"phase {kind} beams={beams} failed")
        return

    print(f"== {args.dtype} ==", flush=True)
    phase = bart if args.kind == "bart" else florence
    phase(dtype, args.beams, args.max_tokens, do_sample=args.do_sample)


if __name__ == "__main__":
    main()
