"""Parity, statistical, and numerical-safety tests for vflorence.layers.sampler.

Validates warp_scores, sample_tokens, and sample_beams against HuggingFace
transformers' TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
and MinPLogitsWarper across normal, BF16-tied, flat, uniform, forced-BOS,
extreme-temperature, and all--inf edge cases.

Run with:  PYTHONPATH=. .venv/bin/python tests/test_sampler.py
"""

import itertools
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import GenerationConfig, LogitsProcessorList
from transformers.generation.logits_process import (
    MinPLogitsWarper,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from vflorence.engine.sequence import Sequence
from vflorence.layers.sampler import (
    _min_tokens_to_keep,
    _safe_softmax,
    sample_beams,
    sample_tokens,
    warp_scores,
)
from vflorence.sampling_params import SamplingParams

DEFAULTS = SamplingParams.from_generation_config(GenerationConfig())
NEG_INF = float("-inf")


def hf_warped_probs(scores: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Apply HF transformers 5.x warpers in exact order and return probabilities."""
    min_keep = _min_tokens_to_keep(params)
    procs = LogitsProcessorList()
    if params.temperature != 1.0:
        procs.append(TemperatureLogitsWarper(float(params.temperature)))
    if params.top_k > 0:
        procs.append(TopKLogitsWarper(params.top_k, min_tokens_to_keep=min_keep))
    if params.top_p < 1.0:
        procs.append(TopPLogitsWarper(float(params.top_p), min_tokens_to_keep=min_keep))
    if params.min_p > 0.0:
        procs.append(MinPLogitsWarper(float(params.min_p), min_tokens_to_keep=min_keep))
    warped = procs(None, scores.clone())
    return torch.softmax(warped, dim=-1)


def our_warped_probs(
    scores: torch.Tensor, params: SamplingParams, *, shift_temp: bool
) -> torch.Tensor:
    """Run warp_scores and scatter compact candidates back to [B, V] probabilities."""
    vals, idx = warp_scores(scores.clone(), params, shift_temp=shift_temp)
    probs = _safe_softmax(vals)
    if idx is None:
        return probs
    full = torch.zeros_like(scores)
    full.scatter_(-1, idx, probs)
    return full


def test_min_tokens_to_keep_matches_hf():
    for num_beams, eos, want in (
        (1, None, 1),
        (1, [], 1),
        (1, 2, 1),
        (1, [2, 7], 1),
        (3, None, 2),
        (3, [], 1),
        (3, 2, 2),
        (3, [2, 7], 3),
        (3, [2, 999], 3),
    ):
        sp = SamplingParams(num_beams=num_beams, eos_token_id=eos).with_defaults(
            DEFAULTS
        )
        got = _min_tokens_to_keep(sp)
        assert got == want, (num_beams, eos, got, want)
    print("[OK] min_tokens_to_keep matches transformers across all EOS forms")


def test_warper_probability_parity():
    torch.manual_seed(0)
    # Build diverse score distributions covering every code path:
    # peaked, flat (uncovered top_p fallback), mixed covered/uncovered batch,
    # BF16-quantized (frequent top_k ties), >16-way tie fallback, log_softmax, forced BOS.
    peaked = torch.randn(3, 300) * 3.0
    peaked[:, 0] += 8.0
    flat = torch.randn(3, 300) * 0.1
    mixed = torch.cat([peaked[:2], flat[:2]], dim=0)
    bf16_tied = (torch.randn(3, 300) * 2.0).to(torch.bfloat16).float()
    many_ties = torch.zeros(2, 300)
    many_ties[:, :30] = 1.0  # 30-way tie at rank k=10 forces >16-way tie fallback
    log_probs = torch.log_softmax(torch.randn(3, 300) * 2.5, dim=-1)
    forced_bos = torch.full((2, 300), NEG_INF)
    forced_bos[:, 7] = 0.0
    small_vocab = torch.randn(3, 20) * 2.0

    inputs = [
        ("peaked", peaked, True),
        ("flat", flat, True),
        ("mixed", mixed, True),
        ("bf16_tied", bf16_tied, True),
        ("many_ties", many_ties, True),
        ("small_vocab", small_vocab, True),
        ("forced_bos", forced_bos, True),
        ("log_probs", log_probs, False),
    ]

    max_diff = 0.0
    count = 0
    for name, scores, shift_temp in inputs:
        num_beams = 1 if shift_temp else 3
        for temp, top_k, top_p, min_p in itertools.product(
            (1e-4, 0.7, 1.0, 2.5),
            (0, 1, 10, 50),
            (0.0, 0.9, 1.0),
            (0.0, 0.05, 1.0),
        ):
            sp = SamplingParams(
                do_sample=True,
                num_beams=num_beams,
                eos_token_id=[2, 7] if num_beams > 1 else 2,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
            ).with_defaults(DEFAULTS)
            want = hf_warped_probs(scores, sp)
            got = our_warped_probs(scores, sp, shift_temp=shift_temp)
            if top_p == 1.0:
                diff = (got - want).abs().max().item()
            else:
                # HF TopPLogitsWarper uses unstable torch.sort(descending=False), so
                # equal-logit ties right on the top_p boundary can break in arbitrary
                # order; verify exact token match for all unique logits and exact
                # sorted-prob multiset match within every equal-logit tie group.
                diff = 0.0
                for r in range(scores.shape[0]):
                    row_diff = (got[r] - want[r]).abs()
                    if row_diff.max().item() <= 1e-5:
                        diff = max(diff, row_diff.max().item())
                        continue
                    for val in scores[r].unique():
                        mask = scores[r] == val
                        d = (
                            (got[r, mask].sort().values - want[r, mask].sort().values)
                            .abs()
                            .max()
                            .item()
                        )
                        diff = max(diff, d)
            max_diff = max(max_diff, diff)
            assert diff <= 1e-5, (
                f"warper mismatch on {name} (T={temp}, k={top_k}, p={top_p}, "
                f"min_p={min_p}, beams={num_beams}): max_diff={diff}"
            )
            count += 1
    print(f"[OK] warper probability parity ({count} cases, max_diff={max_diff:.2e})")


def test_top_p_min_p_underflow_preserves_top_logits():
    # Low temperature causes softmax to underflow to [1.0, 0.0, 0.0, ...] while
    # scores still distinguish rank-2/rank-3 finite tokens from -inf.
    scores = torch.full((1, 200), NEG_INF)
    scores[0, 5] = -0.1
    scores[0, 17] = -0.5
    scores[0, 42] = -2.0
    for top_k, top_p, min_p in (
        (0, 0.9, 0.0),
        (0, 1.0, 0.05),
        (10, 0.9, 0.05),
    ):
        sp = SamplingParams(
            do_sample=True,
            num_beams=3,
            eos_token_id=2,  # min_keep = 2
            temperature=1e-4,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
        ).with_defaults(DEFAULTS)
        vals, idx = warp_scores(scores.clone(), sp, shift_temp=False)
        kept = (
            {int(idx[0, j]) for j in range(vals.shape[-1]) if math.isfinite(vals[0, j])}
            if idx is not None
            else {j for j in range(vals.shape[-1]) if math.isfinite(vals[0, j])}
        )
        assert kept == {5, 17}, (top_k, top_p, min_p, kept)
    print("[OK] low-temperature top_p/min_p preserves true top logits under min_keep=2")


def test_statistical_distribution_parity():
    # 1. Categorical sampling (sample_tokens): chi-square test across compact & full paths.
    logits = torch.tensor([[1.2, 0.4, -0.3, -1.0, NEG_INF, 0.0]])
    expected_p = torch.softmax(logits[0], dim=-1)
    n_draws = 60_000
    for top_k in (0, 5):
        sp = SamplingParams(
            do_sample=True, num_beams=1, temperature=1.0, top_k=top_k, top_p=1.0
        ).with_defaults(DEFAULTS)
        torch.manual_seed(1234 + top_k)
        batch = logits.expand(n_draws, -1).clone()
        draws = sample_tokens(batch, sp)
        counts = Counter(draws)
        assert 4 not in counts, f"masked -inf token 4 was sampled (top_k={top_k})"
        chi2 = sum(
            (counts[i] - n_draws * p) ** 2 / (n_draws * p)
            for i, p in enumerate(expected_p.tolist())
            if p > 0
        )
        # df=4: 99.9% critical value is 18.47
        assert chi2 < 18.5, f"sample_tokens chi2={chi2:.2f} too high (top_k={top_k})"

    # 2. Boundary check: leading, interior, and trailing zeros must never be sampled.
    sparse = torch.tensor([[NEG_INF, NEG_INF, 0.0, NEG_INF, 0.0, NEG_INF]])
    sp_sparse = SamplingParams(do_sample=True, top_k=0).with_defaults(DEFAULTS)
    torch.manual_seed(0)
    picks = set(sample_tokens(sparse.expand(10_000, -1).clone(), sp_sparse))
    assert picks == {2, 4}, f"zero-prob token sampled: {picks}"

    # 3. Ordered without-replacement Plackett-Luce check for BOTH compact and full beam samplers.
    beam_scores = torch.tensor(
        [[-0.3, -1.2], [-0.8, -1.7]], dtype=torch.float32
    )  # 2 beams x 2 tokens = 4 items
    cum_lps = [0.0, -0.4]
    flat_lp = torch.tensor(
        [
            beam_scores[0, 0] + cum_lps[0],
            beam_scores[0, 1] + cum_lps[0],
            beam_scores[1, 0] + cum_lps[1],
            beam_scores[1, 1] + cum_lps[1],
        ]
    )
    probs4 = torch.softmax(flat_lp, dim=-1).tolist()
    exact_pairs = {
        (i, j): probs4[i] * probs4[j] / (1.0 - probs4[i])
        for i in range(4)
        for j in range(4)
        if i != j
    }
    n_trials = 30_000
    for label, top_k in (("compact_gumbel", 1), ("full_hierarchical", 0)):
        # top_k=1 with vocab=2 & min_keep=2 keeps both tokens on compact path;
        # actually k=max(1, 2)=2 == vocab so force vocab=3 with 1 -inf padding to hit compact!
        sp_b = SamplingParams(
            do_sample=True, num_beams=2, eos_token_id=9, top_k=top_k, top_p=1.0
        ).with_defaults(DEFAULTS)
        if label == "compact_gumbel":
            s_in = torch.cat([beam_scores, torch.full((2, 1), NEG_INF)], dim=-1)
            sp_b = SamplingParams(
                do_sample=True, num_beams=2, eos_token_id=9, top_k=2, top_p=1.0
            ).with_defaults(DEFAULTS)
        else:
            s_in = beam_scores
        seqs = [Sequence(0, [1], [3], sp_b), Sequence(0, [1], [3], sp_b)]
        seqs[0].cum_logprob, seqs[1].cum_logprob = cum_lps
        torch.manual_seed(777)
        pair_counts = Counter()
        for _ in range(n_trials):
            cands = sample_beams(seqs, s_in.clone(), sp_b, beams_to_keep=2)[0]
            a = (0 if cands[0][0] is seqs[0] else 1) * 2 + cands[0][1]
            b = (0 if cands[1][0] is seqs[0] else 1) * 2 + cands[1][1]
            assert a != b, "duplicate continuation sampled"
            pair_counts[(a, b)] += 1
        chi2 = sum(
            (pair_counts[pair] - n_trials * p) ** 2 / (n_trials * p)
            for pair, p in exact_pairs.items()
        )
        # df=11: 99.9% critical value is 31.26
        assert chi2 < 31.3, f"{label} Plackett-Luce chi2={chi2:.2f} too high"
    print(
        "[OK] statistical parity (categorical + compact & hierarchical Plackett-Luce)"
    )


def test_extreme_temperatures_and_adversarial_safety():
    torch.manual_seed(0)
    raw = torch.randn(4, 64) * 2.0
    logp = torch.log_softmax(raw, dim=-1)
    all_neg_inf = torch.full((2, 64), NEG_INF)
    mixed_neg_inf = torch.cat([raw[:1], all_neg_inf[:1]], dim=0)

    # 1. Extreme temperatures on num_beams=1 (never NaN / +inf / crash).
    for temp in (1e-300, 1e-45, 1e-39, 1e-38, 1e-4, 1.0, 100.0, 1e39, 1e300):
        for top_k in (-1, 0, 10):
            sp = SamplingParams(
                do_sample=True, num_beams=1, temperature=temp, top_k=top_k, top_p=0.9
            ).with_defaults(DEFAULTS)
            toks = sample_tokens(raw.clone(), sp)
            assert len(toks) == 4 and all(0 <= t < 64 for t in toks), (
                temp,
                top_k,
                toks,
            )
            # Tiny temperature must match exact argmax.
            if temp <= 1e-38:
                assert toks == raw.argmax(dim=-1).tolist(), (temp, toks)

    # 2. All--inf and mixed--inf rows must not crash.
    for top_k, top_p, min_p in ((0, 1.0, 0.0), (10, 0.9, 0.05), (0, 0.9, 0.05)):
        sp = SamplingParams(
            do_sample=True,
            num_beams=1,
            temperature=0.8,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
        ).with_defaults(DEFAULTS)
        toks_all = sample_tokens(all_neg_inf.clone(), sp)
        assert len(toks_all) == 2 and all(0 <= t < 64 for t in toks_all)
        toks_mix = sample_tokens(mixed_neg_inf.clone(), sp)
        assert len(toks_mix) == 2 and all(0 <= t < 64 for t in toks_mix)

    # 3. Extreme temperatures + low-T beam sampling (compact & full-vocab) must never
    # collapse to all--inf or emit random zero-prob tokens.
    for temp in (1e-300, 1e-39, 1e-4, 1.0, 1e39, 1e300):
        for top_k in (0, 10):
            sp = SamplingParams(
                do_sample=True,
                num_beams=3,
                eos_token_id=2,
                temperature=temp,
                top_k=top_k,
            ).with_defaults(DEFAULTS)
            seqs = [Sequence(0, [1], [3], sp) for _ in range(3)]
            for i, s in enumerate(seqs):
                s.cum_logprob = -0.2 * i
            cands = sample_beams(seqs, logp[:3].clone(), sp, beams_to_keep=6)[0]
            assert len(cands) == 6
            assert all(math.isfinite(c[2]) for c in cands), (temp, top_k, cands)
            # At T=1e-4, both compact Gumbel and full hierarchical must select the exact top-6!
            if temp == 1e-4:
                acc = logp[:3] / temp + torch.tensor([[-0.0], [-0.2], [-0.4]])
                want_ids = torch.topk(acc.reshape(-1), 6).indices.tolist()
                got_ids = [seqs.index(p) * 64 + tok for p, tok, _ in cands]
                assert got_ids == want_ids, (top_k, got_ids, want_ids)

    # 4. Mixed beam counts in continuous batching + forced_bos (-inf dropping) + all--inf beam safety.
    for top_k in (0, 10):
        sp = SamplingParams(
            do_sample=True, num_beams=4, eos_token_id=2, top_k=top_k
        ).with_defaults(DEFAULTS)
        # Req 0: 3 live beams; Req 1: 1 beam on forced_bos step; Req 2: 1 beam all--inf.
        seqs = [
            Sequence(0, [1, 4], [3], sp),
            Sequence(0, [1, 5], [3], sp),
            Sequence(0, [1, 6], [3], sp),
            Sequence(1, [1], [3], sp),
            Sequence(2, [1], [3], sp),
        ]
        s_mix = torch.full((5, 64), NEG_INF)
        s_mix[:3] = logp[:3]
        s_mix[3, 0] = 0.0  # forced BOS only
        out = sample_beams(seqs, s_mix, sp, beams_to_keep=8)
        assert len(out[0]) == 8 and all(c[0].request_id == 0 for c in out[0])
        assert len(out[1]) == 1 and out[1][0][1] == 0 and out[1][0][2] == 0.0
        assert len(out[2]) >= 1 and out[2][0][0].request_id == 2
    print(
        "[OK] extreme temperatures, all--inf fallback, mixed beams, and forced-BOS safety"
    )


def main():
    test_min_tokens_to_keep_matches_hf()
    test_warper_probability_parity()
    test_top_p_min_p_underflow_preserves_top_logits()
    test_statistical_distribution_parity()
    test_extreme_temperatures_and_adversarial_safety()


if __name__ == "__main__":
    main()
