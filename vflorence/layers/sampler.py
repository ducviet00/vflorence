"""Fast, numerically safe CPU sampling matching HuggingFace transformers' warpers.

Keeps warping and sampling in compact candidate space whenever top_k or top_p
bounds the active support, avoiding O(V log V) full-vocab sorts and PyTorch's
single-threaded full-vocab CPU torch.multinomial.
"""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F

from ..sampling_params import SamplingParams

_NEG_INF = float("-inf")
_F32_TINY = torch.finfo(torch.float32).tiny
_F32_MAX = torch.finfo(torch.float32).max
# Floor for beam-sampling temperature division (shift=False): leaves every
# realistic temperature untouched while preventing float32 -inf collapse.
_MIN_BEAM_TEMP = 1e-20
# Extra slots probed past top_k so BF16/FP16 ties at the k-th threshold stay
# on the compact path while preserving HF's exact `scores < threshold` tie rule.
_TOP_K_TIE_PAD = 16
_TOP_P_PROBE = 128
_BEAM_BLOCK = 256


def _min_tokens_to_keep(sp: SamplingParams) -> int:
    """Match transformers' min_tokens_to_keep: 1 for single-beam, len(eos)+1 (or 2) for beam."""
    if sp.num_beams > 1:
        return len(sp.eos_ids()) + 1 if sp.eos_token_id is not None else 2
    return 1


def _apply_temperature(
    scores: torch.Tensor, temp: float, *, shift: bool
) -> torch.Tensor:
    """Scale scores by 1/temp safely across the full positive finite range."""
    if temp == 1.0:
        return scores
    temp = float(temp)
    if shift:
        # Row-wise shift is softmax-invariant for num_beams == 1 and prevents
        # positive logits from overflowing to +inf at tiny temperatures.
        row_max = scores.amax(dim=-1, keepdim=True)
        scores.sub_(torch.where(torch.isfinite(row_max), row_max, 0.0))
        if temp < _F32_TINY:
            return torch.where(scores == 0.0, 0.0, _NEG_INF)
        if temp > _F32_MAX:
            return torch.where(torch.isfinite(scores), 0.0, scores)
        scores.div_(temp)
        return scores

    # Beam search preserves cross-beam scale (scores are log_softmax <= 0).
    if temp > _F32_MAX:
        return torch.where(torch.isfinite(scores), 0.0, scores)
    scores.div_(max(temp, _MIN_BEAM_TEMP))
    return scores


def _safe_softmax(scores: torch.Tensor) -> torch.Tensor:
    """Softmax over dim=-1 of 2D [B, W] scores; falls back cleanly on non-finite rows."""
    row_max = scores.amax(dim=-1)
    if torch.isfinite(row_max).all():
        return torch.softmax(scores, dim=-1)
    probs = torch.empty_like(scores)
    finite_rows = torch.isfinite(row_max)
    if finite_rows.any():
        probs[finite_rows] = torch.softmax(scores[finite_rows], dim=-1)
    for row in (~finite_rows).nonzero(as_tuple=False).flatten().tolist():
        s = scores[row]
        pos_inf = torch.isposinf(s)
        finite = torch.isfinite(s)
        if pos_inf.any():
            p = pos_inf.to(scores.dtype)
            probs[row] = p / p.sum()
        elif finite.any():
            probs[row] = torch.softmax(torch.where(finite, s, _NEG_INF), dim=-1)
        else:
            # All -inf or NaN: mirror argmax by putting all mass on index 0.
            p = torch.zeros_like(s)
            p[0] = 1.0
            probs[row] = p
    return probs


def _top_p_sorted(
    vals: torch.Tensor,
    top_p: float,
    min_keep: int,
    *,
    probs: torch.Tensor | None = None,
    tail: torch.Tensor | None = None,
) -> None:
    """In-place nucleus filter on descending-sorted [B, W] scores (exact HF order)."""
    asc_probs = _safe_softmax(vals.flip(-1)) if probs is None else probs.flip(-1)
    cum = asc_probs.cumsum(dim=-1)
    if tail is not None:
        cum = cum + tail
    remove_asc = cum <= (1.0 - top_p)
    remove_asc[..., -min_keep:] = False
    vals.masked_fill_(remove_asc.flip(-1), _NEG_INF)


def _min_p_sorted(vals: torch.Tensor, min_p: float, min_keep: int) -> None:
    """In-place min-p filter on descending-sorted [B, W] scores."""
    probs = _safe_softmax(vals)
    remove = probs < (min_p * probs[:, :1])
    remove[:, : min(min_keep, vals.shape[-1])] = False
    vals.masked_fill_(remove, _NEG_INF)


def _top_p_full(scores: torch.Tensor, top_p: float, min_keep: int) -> None:
    """Exact HF TopPLogitsWarper in place on full-vocab [B, V] rows."""
    sorted_logits, sorted_indices = torch.sort(scores, descending=False)
    cum = _safe_softmax(sorted_logits).cumsum(dim=-1)
    remove_sorted = cum <= (1.0 - top_p)
    remove_sorted[..., -min_keep:] = False
    remove = remove_sorted.scatter(-1, sorted_indices, remove_sorted)
    scores.masked_fill_(remove, _NEG_INF)


def _min_p_full(scores: torch.Tensor, min_p: float, min_keep: int) -> None:
    """Log-space min-p filter in place on full-vocab [B, V] scores (avoids softmax)."""
    row_max = scores.amax(dim=-1, keepdim=True)
    # probs < min_p * max_prob  <=>  scores < row_max + log(min_p)
    remove = scores < (row_max + math.log(min_p))
    if min_keep > 1:
        k = min(min_keep, scores.shape[-1])
        remove.scatter_(-1, torch.topk(scores, k, dim=-1).indices, False)
    scores.masked_fill_(remove, _NEG_INF)


def warp_scores(
    scores: torch.Tensor,
    sp: SamplingParams,
    *,
    shift_temp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply HF sampling warpers (temperature -> top_k -> top_p -> min_p).

    Returns ``(vals, idx)`` where ``idx`` is either ``None`` (full-vocab ``[B, V]``)
    or ``[B, W]`` token indices for the compact candidate scores ``vals``.
    """
    vocab = scores.shape[-1]
    min_keep = _min_tokens_to_keep(sp)
    top_p = float(sp.top_p)
    min_p = float(sp.min_p)

    # Path 1: top_k > 0 (HF default is 50). Positive temperature is strictly monotonic,
    # so extracting the compact top-k slice first is mathematically identical to HF.
    if sp.top_k > 0:
        k = max(sp.top_k, min_keep)
        if k < vocab:
            k_probe = min(k + _TOP_K_TIE_PAD, vocab)
            vals, idx = torch.topk(scores, k_probe, dim=-1, sorted=True)
            threshold = vals[:, k - 1 : k]
            covered = (
                k_probe == vocab
                or ((vals[:, -1:] < threshold) | (threshold == _NEG_INF)).all().item()
            )
            if covered:
                vals.masked_fill_(vals < threshold, _NEG_INF)
                vals = _apply_temperature(vals, sp.temperature, shift=shift_temp)
                if top_p < 1.0:
                    _top_p_sorted(vals, top_p, min_keep)
                if min_p > 0.0:
                    _min_p_sorted(vals, min_p, min_keep)
                return vals, idx
            # Rare >16-way tie at rank k: mask in full-vocab space, then continue below.
            scores.masked_fill_(scores < threshold, _NEG_INF)

    scores = _apply_temperature(scores, sp.temperature, shift=shift_temp)

    # Path 2: top_p < 1.0 without compact top_k. Probe top K logits first so peaked
    # distributions skip full-vocab torch.sort; fall back per row for flat tails.
    if top_p < 1.0:
        probs = _safe_softmax(scores)
        probe_k = min(max(_TOP_P_PROBE, min_keep + 1), vocab)
        top_vals, top_idx = torch.topk(scores, probe_k, dim=-1, sorted=True)
        top_probs = probs.gather(-1, top_idx)
        covered_rows = (
            torch.ones(scores.shape[0], dtype=torch.bool)
            if probe_k == vocab or top_p == 0.0
            else (top_probs[:, :-1].sum(dim=-1) >= top_p + 1e-5)
            | (top_probs[:, -1] == 0.0)
        )
        if covered_rows.all().item():
            tail = (1.0 - top_probs.sum(dim=-1, keepdim=True)).clamp_(min=0.0)
            _top_p_sorted(top_vals, top_p, min_keep, probs=top_probs, tail=tail)
            if min_p > 0.0:
                _min_p_sorted(top_vals, min_p, min_keep)
            return top_vals, top_idx

        if covered_rows.any().item():
            cov_vals = top_vals[covered_rows]
            cov_probs = top_probs[covered_rows]
            tail = (1.0 - cov_probs.sum(dim=-1, keepdim=True)).clamp_(min=0.0)
            _top_p_sorted(cov_vals, top_p, min_keep, probs=cov_probs, tail=tail)
            full_cov = torch.full(
                (cov_vals.shape[0], vocab), _NEG_INF, dtype=scores.dtype
            )
            full_cov.scatter_(-1, top_idx[covered_rows], cov_vals)
            scores[covered_rows] = full_cov
        uncov_rows = ~covered_rows
        uncov_scores = scores[uncov_rows]
        _top_p_full(uncov_scores, top_p, min_keep)
        scores[uncov_rows] = uncov_scores
        if min_p > 0.0:
            _min_p_full(scores, min_p, min_keep)
        return scores, None

    # Path 3: top_k == 0 and top_p == 1.0.
    if min_p > 0.0:
        _min_p_full(scores, min_p, min_keep)
    return scores, None


def sample_tokens(scores: torch.Tensor, sp: SamplingParams) -> list[int]:
    """Sample one token per row (num_beams == 1) via in-place CDF + searchsorted."""
    vals, idx = warp_scores(scores, sp, shift_temp=True)
    probs = _safe_softmax(vals)
    # In-place cumsum avoids a 6.5 MB mmap allocation on full-vocab rows.
    cdf = probs.cumsum_(dim=-1)
    u = ((1.0 - torch.rand(cdf.shape[0], 1, dtype=cdf.dtype)) * cdf[:, -1:]).clamp_(
        min=_F32_TINY
    )
    pick = torch.searchsorted(cdf, u, right=False).clamp_(max=cdf.shape[-1] - 1)
    if idx is not None:
        pick = idx.gather(-1, pick)
    return pick.squeeze(1).tolist()


def sample_beams(
    seqs, scores: torch.Tensor, sp: SamplingParams, beams_to_keep: int
) -> dict[int, list]:
    """Sample up to beams_to_keep continuations without replacement per request."""
    vals, idx = warp_scores(scores, sp, shift_temp=False)
    groups: dict[int, list[int]] = defaultdict(list)
    for row, seq in enumerate(seqs):
        groups[seq.request_id].append(row)

    if idx is not None:
        return _sample_beams_compact(seqs, vals, idx, groups, beams_to_keep)
    return _sample_beams_full(seqs, vals, groups, beams_to_keep)


def _sample_beams_compact(
    seqs,
    vals: torch.Tensor,
    idx: torch.Tensor,
    groups: dict[int, list[int]],
    beams_to_keep: int,
) -> dict[int, list]:
    """Batched Gumbel-Top-K over compact [B, m] candidates (exact Plackett-Luce)."""
    req_ids = list(groups.keys())
    row_groups = list(groups.values())
    max_beams = max(len(rows) for rows in row_groups)
    m = vals.shape[-1]

    # Pack variable per-request beam counts into [R, max_beams, m], padded with -inf.
    acc = torch.full((len(req_ids), max_beams, m), _NEG_INF, dtype=vals.dtype)
    for r, rows in enumerate(row_groups):
        cum = torch.tensor(
            [seqs[i].cum_logprob for i in rows], dtype=vals.dtype
        ).unsqueeze(-1)
        acc[r, : len(rows)] = vals[rows] + cum
    flat_acc = acc.view(len(req_ids), max_beams * m)

    k = min(beams_to_keep, max_beams * m)
    # Gumbel-Top-K in log space: exact without-replacement sampling, immune to exp underflow.
    noise = torch.empty_like(flat_acc).exponential_(1.0).clamp_(min=_F32_TINY).log_()
    picked = torch.topk(flat_acc - noise, k, dim=-1).indices
    picked_scores = flat_acc.gather(-1, picked)

    sampled: dict[int, list] = {}
    idx_list = idx.tolist()
    for r, (request_id, rows) in enumerate(zip(req_ids, row_groups)):
        candidates = []
        for flat_i, score in zip(picked[r].tolist(), picked_scores[r].tolist()):
            beam_pos = flat_i // m
            if beam_pos >= len(rows):
                continue
            row = rows[beam_pos]
            candidates.append((seqs[row], idx_list[row][flat_i % m], score))
        # Drop -inf zero-probability draws (e.g. forced_bos_token_id) unless all are -inf.
        finite = [c for c in candidates if math.isfinite(c[2])]
        if finite:
            sampled[request_id] = finite
        elif candidates:
            sampled[request_id] = candidates[:1]
        else:
            row = rows[0]
            sampled[request_id] = [(seqs[row], idx_list[row][0], _NEG_INF)]
    return sampled


def _sample_beams_full(
    seqs,
    scores: torch.Tensor,
    groups: dict[int, list[int]],
    beams_to_keep: int,
) -> dict[int, list]:
    """Per-request L2-resident 2-level hierarchical without-replacement sampler."""
    vocab_size = scores.shape[-1]
    sampled: dict[int, list] = {}
    for request_id, rows in groups.items():
        cum = torch.tensor(
            [seqs[r].cum_logprob for r in rows], dtype=scores.dtype
        ).unsqueeze(-1)
        acc = (scores[rows] + cum).reshape(-1)
        n = acc.numel()
        k = min(beams_to_keep, n)

        probs = _safe_softmax(acc.unsqueeze(0)).squeeze(0)
        n_blocks = math.ceil(n / _BEAM_BLOCK)
        pad = n_blocks * _BEAM_BLOCK - n
        p_blocks = (F.pad(probs, (0, pad)) if pad else probs).view(
            n_blocks, _BEAM_BLOCK
        )
        bsum = p_blocks.sum(dim=-1)

        picks: list[int] = []
        while len(picks) < k:
            bcdf = bsum.cumsum(dim=0)
            btot = float(bcdf[-1].item())
            if btot <= _F32_TINY:
                break
            u_b = ((1.0 - torch.rand((), dtype=bcdf.dtype)) * btot).clamp_(
                min=_F32_TINY
            )
            b = min(
                int(torch.searchsorted(bcdf, u_b, right=False).item()),
                n_blocks - 1,
            )
            block_p = p_blocks[b]
            scdf = block_p.cumsum(dim=0)
            stot = float(scdf[-1].item())
            if stot <= _F32_TINY:
                bsum[b] = 0.0
                continue
            u_s = ((1.0 - torch.rand((), dtype=scdf.dtype)) * stot).clamp_(
                min=_F32_TINY
            )
            s = min(
                int(torch.searchsorted(scdf, u_s, right=False).item()),
                _BEAM_BLOCK - 1,
            )
            flat_i = b * _BEAM_BLOCK + s
            block_p[s] = 0.0
            bsum[b] = block_p.sum()
            if flat_i < n:
                picks.append(flat_i)

        # If remaining probabilities underflowed (e.g. very low temperature), fill
        # remaining slots with the highest-scoring unpicked finite candidates.
        if len(picks) < k:
            rem = acc.clone()
            if picks:
                rem[picks] = _NEG_INF
            extra_vals, extra_ids = torch.topk(rem, k - len(picks))
            for idx_i, val in zip(extra_ids.tolist(), extra_vals.tolist()):
                if math.isfinite(val):
                    picks.append(idx_i)

        candidates = [
            (seqs[rows[i // vocab_size]], i % vocab_size, float(acc[i].item()))
            for i in picks
        ]
        finite = [c for c in candidates if math.isfinite(c[2])]
        sampled[request_id] = finite or candidates[:1] or [(seqs[rows[0]], 0, _NEG_INF)]
    return sampled
