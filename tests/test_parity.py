"""Greedy/beam parity against HuggingFace on a tiny random BART.

Run with:  PYTHONPATH=. python tests/test_parity.py
"""

import os
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

from vflorence import LLM, Request, SamplingParams

MODEL = "hf-internal-testing/tiny-random-BartForConditionalGeneration"
TEXT = "The quick brown fox jumps over the lazy dog."
BATCH = [TEXT, "A second, noticeably longer sentence used to exercise batching."]


def main():
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(MODEL)
    config.d_model = 64
    config.encoder_attention_heads = 2
    config.decoder_attention_heads = 2
    config.encoder_ffn_dim = 64
    config.decoder_ffn_dim = 64

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForSeq2SeqLM.from_config(config).eval()
    inputs = tokenizer(TEXT, return_tensors="pt")
    text_req = Request(inputs["input_ids"][0].tolist())
    batch_reqs = [Request(tokenizer(t)["input_ids"]) for t in BATCH]

    with TemporaryDirectory() as tmpdir:
        hf.save_pretrained(tmpdir)
        llm = LLM(tmpdir, max_num_seqs=8)

    # ModelRunner.__init__ warms up: generate must not compile anything new.
    graphs = lambda: torch._dynamo.utils.counters["stats"]["unique_graphs"]
    warm = graphs()
    assert warm > 0, "warmup compiled nothing"
    llm.generate(text_req, SamplingParams(max_tokens=4), use_tqdm=False)
    llm.generate(batch_reqs, SamplingParams(max_tokens=4, num_beams=2), use_tqdm=False)
    # Equal lengths: one batched encoder forward.
    llm.generate([text_req] * 3, SamplingParams(max_tokens=4), use_tqdm=False)
    llm.generate(
        text_req,
        SamplingParams(max_tokens=4, do_sample=True, temperature=0.8, top_k=10),
        use_tqdm=False,
    )
    llm.generate(
        batch_reqs,
        SamplingParams(max_tokens=4, num_beams=2, do_sample=True, top_k=10, top_p=0.9),
        use_tqdm=False,
    )
    llm.add_request(
        text_req, SamplingParams(max_tokens=2)
    )  # the step() API, no generate
    while not llm.is_finished():
        llm.step()
    assert graphs() == warm, "generate compiled a graph the warmup missed"
    assert not llm.runner._cross_pages and not llm.runner.mm_cache
    print(f"[OK] warmup compiled all {warm} graphs")

    for beams in (1, 2, 4):
        params = SamplingParams(max_tokens=12, num_beams=beams)
        ours = llm.generate(text_req, sampling_params=params)[0].completion_token_ids
        with torch.no_grad():
            ref = hf.generate(
                **inputs,
                max_new_tokens=12,
                num_beams=beams,
                do_sample=False,
            )
        ref_tokens = ref[0].tolist()[1:]
        assert ours == ref_tokens, (beams, ours, ref_tokens)
        print(f"[OK] beams={beams}: {ours!r}")

    # A batch must give the same tokens as running each prompt on its own
    # (exercises the batched encoder + cross-attn cache, and for beams > 1 the
    # grouped log_softmax/processor/topk).  EOS is suppressed so the requests
    # stay the same decoder length and batch into one group.
    for beams in (1, 2, 4):
        params = SamplingParams(max_tokens=12, num_beams=beams, min_length=13)
        batched = [
            o.completion_token_ids
            for o in llm.generate(batch_reqs, sampling_params=params)
        ]
        single = [
            llm.generate(req, sampling_params=params)[0].completion_token_ids
            for req in batch_reqs
        ]
        for i, (b, s) in enumerate(zip(batched, single)):
            assert b == s, (beams, i, b, s)
            print(f"[OK] batch-vs-single beams={beams} seq={i}: {b!r}")

    # Sample decoding (do_sample=True): greedy-limit parity vs HF, determinism,
    # cross-seed diversity, forced BOS/EOS + early_stopping, compact & full-vocab paths.
    with torch.no_grad():
        greedy_ref = hf.generate(
            **inputs, max_new_tokens=12, num_beams=1, do_sample=False
        )[0].tolist()[1:]
    for label, sp_kwargs in (
        ("top_k=1", {"top_k": 1, "top_p": 1.0, "min_p": 0.0}),
        ("top_p=0.0", {"top_k": 0, "top_p": 0.0, "min_p": 0.0}),
        ("min_p=1.0", {"top_k": 0, "top_p": 1.0, "min_p": 1.0}),
    ):
        params = SamplingParams(
            max_tokens=12, num_beams=1, do_sample=True, temperature=0.8, **sp_kwargs
        )
        got = llm.generate(text_req, params, use_tqdm=False)[0].completion_token_ids
        assert got == greedy_ref, (label, got, greedy_ref)
    print("[OK] do_sample greedy-limit parity vs HF (top_k=1, top_p=0.0, min_p=1.0)")

    for beams, top_k in ((1, 10), (1, 0), (2, 10), (4, 10), (2, 0)):
        params = SamplingParams(
            max_tokens=12,
            num_beams=beams,
            do_sample=True,
            temperature=0.9,
            top_k=top_k,
            top_p=0.95,
            min_p=0.02,
            forced_bos_token_id=0,
            forced_eos_token_id=config.eos_token_id,
            early_stopping=True,
        )
        torch.manual_seed(42)
        run_a = [
            o.completion_token_ids
            for o in llm.generate(batch_reqs, params, use_tqdm=False)
        ]
        torch.manual_seed(42)
        run_b = [
            o.completion_token_ids
            for o in llm.generate(batch_reqs, params, use_tqdm=False)
        ]
        assert run_a == run_b, (beams, top_k, run_a, run_b)
        assert all(seq and seq[0] == 0 for seq in run_a), (beams, top_k, run_a)
        seen = {tuple(run_a[0])}
        for seed in range(1, 8):
            torch.manual_seed(seed)
            seen.add(
                tuple(
                    llm.generate(text_req, params, use_tqdm=False)[
                        0
                    ].completion_token_ids
                )
            )
        assert len(seen) > 1, (
            f"expected diverse samples for beams={beams} top_k={top_k}"
        )
    print("[OK] do_sample FP32 determinism, diversity, forced BOS/EOS (beams=1,2,4)")

    # early_stopping: a small EOS bias plus min_length makes beams finish at
    # different steps, so True and False give different outputs here.
    # BART-large-CNN and Florence-2 ship with early_stopping=True.
    with torch.no_grad():
        hf.final_logits_bias[0, config.eos_token_id] += 0.2
    with TemporaryDirectory() as tmpdir:
        hf.save_pretrained(tmpdir)
        llm = LLM(tmpdir, max_num_seqs=8)
    for beams in (2, 4):
        for early_stopping in (False, True):
            params = SamplingParams(
                max_tokens=12,
                num_beams=beams,
                min_length=4,
                early_stopping=early_stopping,
            )
            ours = llm.generate(text_req, sampling_params=params)[
                0
            ].completion_token_ids
            with torch.no_grad():
                ref = hf.generate(
                    **inputs,
                    max_new_tokens=12,
                    num_beams=beams,
                    early_stopping=early_stopping,
                    min_length=4,
                    do_sample=False,
                )
            ref_tokens = [t for t in ref[0].tolist()[1:] if t != config.pad_token_id]
            assert ours == ref_tokens, (beams, early_stopping, ours, ref_tokens)
            print(f"[OK] beams={beams} early_stopping={early_stopping}: {ours!r}")

    # float16: warmup covers all graphs, greedy/beam parity vs HF fp16, batch-vs-single.
    with torch.no_grad():
        hf.final_logits_bias[0, config.eos_token_id] -= 0.2
    with TemporaryDirectory() as tmpdir:
        hf.save_pretrained(tmpdir)
        llm_fp16 = LLM(tmpdir, max_num_seqs=8, dtype=torch.float16)
    warm_fp16 = graphs()
    llm_fp16.generate(text_req, SamplingParams(max_tokens=4), use_tqdm=False)
    llm_fp16.generate(
        batch_reqs, SamplingParams(max_tokens=4, num_beams=2), use_tqdm=False
    )
    llm_fp16.generate([text_req] * 3, SamplingParams(max_tokens=4), use_tqdm=False)
    llm_fp16.add_request(text_req, SamplingParams(max_tokens=2))
    while not llm_fp16.is_finished():
        llm_fp16.step()
    assert graphs() == warm_fp16, "float16 generate compiled a graph the warmup missed"
    print("[OK] float16 warmup compiled all graphs")

    hf_fp16 = hf.to(torch.float16).eval()
    for beams in (1, 2, 4):
        params = SamplingParams(max_tokens=12, num_beams=beams)
        ours = llm_fp16.generate(text_req, sampling_params=params)[
            0
        ].completion_token_ids
        with torch.no_grad():
            ref = hf_fp16.generate(
                **inputs,
                max_new_tokens=12,
                num_beams=beams,
                do_sample=False,
            )
        ref_tokens = ref[0].tolist()[1:]
        assert ours == ref_tokens, ("float16", beams, ours, ref_tokens)
        print(f"[OK] float16 beams={beams}: {ours!r}")

    for beams in (1, 2, 4):
        params = SamplingParams(max_tokens=12, num_beams=beams, min_length=13)
        batched = [
            o.completion_token_ids
            for o in llm_fp16.generate(batch_reqs, sampling_params=params)
        ]
        single = [
            llm_fp16.generate(req, sampling_params=params)[0].completion_token_ids
            for req in batch_reqs
        ]
        for i, (b, s) in enumerate(zip(batched, single)):
            assert b == s, ("float16", beams, i, b, s)
            print(f"[OK] float16 batch-vs-single beams={beams} seq={i}: {b!r}")

    # float16 sampling smoke (determinism + clean completion for beams=1 and beams=2).
    for beams in (1, 2):
        params = SamplingParams(
            max_tokens=12,
            num_beams=beams,
            do_sample=True,
            temperature=0.8,
            top_k=10,
            top_p=0.9,
            min_p=0.05,
        )
        torch.manual_seed(7)
        a = llm_fp16.generate(batch_reqs, params, use_tqdm=False)
        torch.manual_seed(7)
        b = llm_fp16.generate(batch_reqs, params, use_tqdm=False)
        assert [o.completion_token_ids for o in a] == [
            o.completion_token_ids for o in b
        ]
        assert all(len(o.completion_token_ids) > 0 for o in a)
    print("[OK] float16 do_sample beams=1,2 determinism")


if __name__ == "__main__":
    main()
