"""Training-free read-side mid-depth differential KV denoising (Q-Denoise),
causal online compression-ratio gating (CR Gate), and zero-model-tuning
Bayesian log-prior attention bias (``bayes_kl_gated``) for Later-Use Memory.

Pure PyTorch + Python stdlib (zero import-time model loading) so all operators
can be unit-tested on CPU and opted into from ``m150.py`` / ``m153.py``.

Supported opt-in modes (via ``QDenoiseConfig.mode``):
  - ``"hard"`` (default when ``--qdenoise`` is set): fixed-config differential
    Top-k in-manifold compact KV gather with hard CR gate (``CR >= min_cr``).
  - ``"soft"``: fixed-config differential three-tier soft attention logit bias
    (``+0.5 / 0.0 / -3.0``) with zero hard token deletion.
  - ``"bayes_kl_gated"``: zero model-specific tuning closed-form read-side
    denoising with (1) automatic relative-depth layer selection
    ``(l + 1) / N_L in [0.35, 0.70]`` and per-layer KL-sharpness weighting,
    (2) per-KV-head least-squares orthogonal projection for visual-sink removal,
    (3) continuous log-CR scaling ``s(CR)`` with exact zero-overhead bypass for
    ``CR <= 1.2``, and (4) Bayesian log-prior attention bias modulated by
    per-question entropy/KL gating ``g_eff(q) = 1 - exp(-D_KL(pi_q || pi_unif))``.
  - ``"bayes_logprior"``: ungated variant of ``bayes_kl_gated`` (``g_eff = 1``).

Design invariants:
  - Strictly read-side and training-free: zero write-side changes, zero KV
    budget overflow (``over_base_max == 0``), zero trained parameters.
  - 100% of the prompt prefix and 100% of the recent window are preserved
    untouched across all modes; original 3D MRoPE keys and values are never
    altered.
  - Purely causal gating: ``CR = L_stream / max(1, L_old + L_rec)`` uses only
    the streaming model's own online token counter and current active cache
    length (zero dataset labels, zero external metadata). When bypassed,
    Q-Denoise executes zero extra forward calls and returns bit-identical
    baseline outputs.
"""

from dataclasses import dataclass
import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

VALID_QDENOISE_MODES = ("hard", "soft", "bayes_kl_gated", "bayes_logprior")


class QDenoiseProbeStop(Exception):
    """Sentinel raised right after the deepest judge layer in Stage A probe."""


@dataclass
class QDenoiseConfig:
    """Configuration for opt-in read-side Q-Denoise + causal CR Gate."""

    enabled: bool = False
    mode: str = "hard"
    # Fixed-config hard / soft options (backward-compatible defaults)
    keep_ratio: float = 0.10
    min_cr_trigger: float = 10.0
    min_old_trigger: int = 2048
    min_keep_tokens: int = 512
    topk_q: int = 4
    lam_diff: float = 1.0
    w_topk: float = 0.65
    w_last: float = 0.35
    soft_top_keep_frac: float = 0.15
    soft_peak_boost_frac: float = 0.05
    soft_suppress_neg: float = -3.0
    soft_peak_pos: float = 0.5
    # Shared temporal aggregation & timestamp anchor constants
    density_power: float = 0.5
    smooth_radius: int = 6
    ts_pad_sec: float = 20.0
    use_timestamp_anchor: bool = True
    # Model-agnostic shared constants for zero-tuning Bayesian modes
    depth_low: float = 0.35
    depth_high: float = 0.70
    cr_bypass: float = 1.2
    cr_full: float = 10.0
    unif_mix_alpha: float = 0.05
    bias_clamp: float = 3.0


# =============================================================================
# Streaming Index & Explicit Timestamp Helpers (Zero External Metadata)
# =============================================================================

def build_tok2chunk_table(
    spans: Sequence[Tuple[int, int]],
    total_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Map every stream token index to its 1-second chunk index (-1 for prefix)."""
    t2c = torch.full((int(total_seq_len),), -1, dtype=torch.long, device=device)
    for k, (a, b) in enumerate(spans):
        t2c[a:b] = int(k)
    return t2c


_TS_TOKEN = r"(?:(?:\d{1,2}:)?\d{1,2}:\d{2})"
_TS_RANGE_RE = re.compile(
    rf"(?<!\d)({_TS_TOKEN})\s*(?:-|–|—|~|to)\s*({_TS_TOKEN})(?!\d)",
    re.IGNORECASE,
)
_TS_SINGLE_RE = re.compile(rf"(?<!\d)({_TS_TOKEN})(?!\d)")


def _parse_ts_str(ts: str) -> Optional[float]:
    parts = [int(x) for x in ts.strip().split(":")]
    if len(parts) == 2:
        mm, ss = parts
        if ss >= 60:
            return None
        return float(mm * 60 + ss)
    if len(parts) == 3:
        hh, mm, ss = parts
        if mm >= 60 or ss >= 60:
            return None
        return float(hh * 3600 + mm * 60 + ss)
    return None


def parse_explicit_timestamps(
    question_stem: str,
    max_sec: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """Parse explicit timestamps or ranges from the question stem text only."""
    if not question_stem:
        return []
    intervals: List[Tuple[float, float]] = []
    consumed_spans: List[Tuple[int, int]] = []

    for m in _TS_RANGE_RE.finditer(question_stem):
        t_a = _parse_ts_str(m.group(1))
        t_b = _parse_ts_str(m.group(2))
        if t_a is None or t_b is None:
            continue
        if t_a > t_b:
            t_a, t_b = t_b, t_a
        if max_sec is not None and t_a > float(max_sec) + 15.0:
            continue
        intervals.append((t_a, t_b))
        consumed_spans.append((m.start(), m.end()))

    for m in _TS_SINGLE_RE.finditer(question_stem):
        s, e = m.start(), m.end()
        if any(cs <= s and e <= ce for cs, ce in consumed_spans):
            continue
        t_a = _parse_ts_str(m.group(1))
        if t_a is None:
            continue
        if max_sec is not None and t_a > float(max_sec) + 15.0:
            continue
        intervals.append((t_a, t_a))

    return intervals


def compute_content_len(tokenizer, content_text: str, full_len: int) -> int:
    """Number of leading query tokens belonging to question+options content.

    Tokens ``[0 : content_len)`` are question+options content;
    tokens ``[content_len : full_len - 1)`` are generic instruction/chat-template
    boilerplate used for differential visual-sink cancellation;
    token ``full_len - 1`` is the final decision position.
    """
    cnt_ids = tokenizer.encode(content_text, add_special_tokens=False)
    return max(1, min(len(cnt_ids), max(1, int(full_len) - 2)))


# =============================================================================
# Causal Online Compression-Ratio Gate & Mid-Depth Judge Layer Selection
# =============================================================================

def compute_stream_compression_ratio(
    total_streamed_tokens: int,
    active_old_len: int,
    rec_len: int,
) -> float:
    """Purely causal online compression ratio ``CR = L_stream / max(1, L_old + L_rec)``.

    Uses only the streaming model's own online token counter and current active
    cache length (zero dataset labels, zero external metadata, zero lookahead).
    """
    denom = max(1, int(active_old_len) + int(rec_len))
    return float(total_streamed_tokens) / float(denom)


def should_trigger_qdenoise(
    lay: Sequence[dict],
    total_streamed_tokens: int,
    min_old_trigger: int = 2048,
    min_cr_trigger: float = 10.0,
) -> Tuple[bool, float, str]:
    """Evaluate both causal read-side trigger guards before running Stage A probe.

    Returns:
        (triggered, compression_ratio, reason)
    """
    max_old = max((int(d["old"]) for d in lay), default=0)
    n_rec = int(lay[0]["rec"]) if lay else 0
    cr = compute_stream_compression_ratio(total_streamed_tokens, max_old, n_rec)
    if max_old <= int(min_old_trigger):
        return False, cr, "below_min_old"
    if float(min_cr_trigger) > 0.0 and cr < float(min_cr_trigger):
        return False, cr, "below_min_cr"
    return True, cr, "triggered"


def select_judge_layer_weights(
    full_layers: Sequence[int],
    lay: Sequence[dict],
) -> List[Tuple[int, float]]:
    """Auto-select mid-depth full-attention judge layers among active store layers.

    Skips shallow layers dominated by local/sink patterns:
      - 3 active layers (e.g. Qwen3.5-2B ``[3, 7, 11]``): ``[(7, 0.30), (11, 0.70)]``
      - 4 active layers (e.g. Qwen3.5-4B/9B ``[3, 7, 11, 15]``): ``[(11, 0.30), (15, 0.70)]``
      - 5+ active layers: ``[(active[-3], 0.20), (active[-2], 0.40), (active[-1], 0.40)]``
    """
    active = [int(full_layers[j]) for j in range(len(full_layers)) if int(lay[j]["old"]) > 0]
    if len(active) <= 1:
        return [(active[0], 1.0)] if active else []
    if len(active) == 2:
        return [(active[1], 1.0)]
    if len(active) == 3:
        return [(active[1], 0.30), (active[2], 0.70)]
    if len(active) == 4:
        return [(active[2], 0.30), (active[3], 0.70)]
    return [(active[-3], 0.20), (active[-2], 0.40), (active[-1], 0.40)]


# =============================================================================
# Stage A: Half-Depth Differential Attention Probe & Chunk Timeline
# =============================================================================

@torch.no_grad()
def compute_probe_token_stats(
    query: torch.Tensor,
    key: torch.Tensor,
    scaling: float,
    prefix_len: int,
    n_old: int,
    content_len: int,
    topk_q: int = 4,
) -> Dict[str, torch.Tensor]:
    """Compute exact full-softmax attention stats from query tokens to old memory.

    Args:
        query: ``(1, Hq, nq, D)`` post-RoPE query tensor for the question suffix.
        key: ``(1, Hk, nk, D)`` key tensor where ``nk = P + n_old + n_rec + nq``.
        scaling: attention scale (typically ``D ** -0.5``).
        prefix_len: prompt prefix length ``P``.
        n_old: number of stored old-memory entries in this layer.
        content_len: leading token count belonging to question+options content.
            Tokens ``[content_len : nq - 1)`` are boilerplate template tokens;
            token ``nq - 1`` is the final decision token.
        topk_q: number of top content query tokens averaged per old token.

    Returns:
        Dict of float32 tensors with shape ``(Hk, n_old)`` on ``query.device``:
        ``p_cnt_topk``, ``p_cnt_mean``, ``p_last``, ``p_tmpl``.
    """
    _, Hq, nq, _ = query.shape
    _, Hk, nk, _ = key.shape
    assert nq >= 1 and nk >= prefix_len + n_old + nq, (nq, nk, prefix_len, n_old)
    rep = Hq // Hk
    nc = nk - nq

    k_rep = key.repeat_interleave(rep, dim=1)
    logits = torch.matmul(query.float(), k_rep.float().transpose(-1, -2)) * float(scaling)
    if nq > 1:
        causal = torch.triu(torch.ones(nq, nq, dtype=torch.bool, device=query.device), diagonal=1)
        logits[:, :, :, nc:].masked_fill_(causal[None, None], float("-inf"))
    probs = torch.softmax(logits, dim=-1)[0]  # (Hq, nq, nk)

    p_old = probs[:, :, prefix_len : prefix_len + n_old]  # (Hq, nq, n_old)
    p_old_kv = p_old.view(Hk, rep, nq, n_old).sum(dim=1)  # (Hk, nq, n_old)

    c_end = max(1, min(int(content_len), nq))
    p_cnt = p_old_kv[:, :c_end, :]
    p_cnt_max = p_cnt.max(dim=1).values
    k_eff = min(int(topk_q), c_end)
    if k_eff == c_end:
        p_cnt_topk = p_cnt.mean(dim=1)
    else:
        p_cnt_topk = p_cnt.topk(k_eff, dim=1).values.mean(dim=1)
    p_cnt_mean = p_cnt.mean(dim=1)
    p_last = p_old_kv[:, nq - 1, :]

    if c_end < nq - 1:
        p_tmpl = p_old_kv[:, c_end : nq - 1, :].mean(dim=1)
    else:
        p_tmpl = torch.zeros_like(p_last)

    return {
        "p_cnt_max": p_cnt_max,
        "p_cnt_topk": p_cnt_topk,
        "p_cnt_mean": p_cnt_mean,
        "p_last": p_last,
        "p_tmpl": p_tmpl,
    }


@torch.no_grad()
def build_chunk_relevance_timeline(
    probe_stats_by_layer: Dict[int, Dict[str, torch.Tensor]],
    judge_layer_weights: Sequence[Tuple[int, float]],
    otok_by_layer: Dict[int, torch.Tensor],
    tok2chunk: torch.Tensor,
    nC: int,
    lam_diff: float = 1.0,
    w_topk: float = 0.65,
    w_last: float = 0.35,
    density_power: float = 0.5,
    smooth_radius: int = 6,
    ts_intervals: Sequence[Tuple[float, float]] = (),
    ts_pad_sec: float = 20.0,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], dict]:
    """Aggregate mid-depth differential attention into a 1-second chunk timeline."""
    device = tok2chunk.device
    chunk_sum = torch.zeros(nC, dtype=torch.float32, device=device)
    chunk_cnt = torch.zeros(nC, dtype=torch.float32, device=device)
    per_layer_tok_scores: Dict[int, torch.Tensor] = {}

    for li, lw in judge_layer_weights:
        st = probe_stats_by_layer.get(li)
        if st is None:
            continue
        otok_li = otok_by_layer[li]
        if otok_li.shape[1] == 0:
            continue

        raw_q = float(w_topk) * st["p_cnt_topk"] + float(w_last) * st["p_last"]
        if lam_diff > 0.0:
            net_s = (raw_q - float(lam_diff) * st["p_tmpl"]).clamp_min(0.0)
        else:
            net_s = raw_q.clamp_min(0.0)

        denom = net_s.sum().clamp_min(1e-8)
        net_norm = net_s / denom
        per_layer_tok_scores[li] = net_norm

        c_idx = tok2chunk[otok_li].clamp(0, nC - 1).reshape(-1)
        vals = (float(lw) * net_norm).reshape(-1)
        chunk_sum.scatter_add_(0, c_idx, vals)
        chunk_cnt.scatter_add_(0, c_idx, torch.ones_like(vals))

    if density_power > 0.0:
        chunk_score = chunk_sum / (chunk_cnt.pow(float(density_power)) + 1.0)
    else:
        chunk_score = chunk_sum

    R = int(smooth_radius)
    if R > 0 and nC > 1:
        offs = torch.arange(-R, R + 1, dtype=torch.float32, device=device)
        kern = (1.0 - offs.abs() / float(R + 1)).clamp_min(0.0)
        kern = kern / kern.sum()
        x = chunk_score.view(1, 1, nC)
        x_pad = F.pad(x, (R, R), mode="replicate")
        chunk_smooth = F.conv1d(x_pad, kern.view(1, 1, -1)).view(nC)
    else:
        chunk_smooth = chunk_score.clone()

    s_pos = chunk_smooth.clamp_min(0.0)
    s_tot = float(s_pos.sum().item())
    if s_tot > 1e-12 and nC > 1:
        p = s_pos / s_tot
        ent = -float((p * (p + 1e-12).log()).sum().item())
        norm_ent = max(0.0, min(1.0, ent / math.log(float(nC))))
        peak_ratio = float(p.max().item() * float(nC))
    else:
        norm_ent = 1.0
        peak_ratio = 1.0

    if ts_intervals:
        boost_val = max(float(chunk_smooth.max().item()) * 1.5, 1e-4)
        t_axis = torch.arange(nC, dtype=torch.float32, device=device)
        ts_mask = torch.zeros(nC, dtype=torch.bool, device=device)
        for ta, tb in ts_intervals:
            ts_mask |= (t_axis >= float(ta) - float(ts_pad_sec)) & (t_axis <= float(tb) + float(ts_pad_sec))
        if ts_mask.any():
            chunk_smooth = torch.where(ts_mask, chunk_smooth + boost_val, chunk_smooth)

    meta = {
        "norm_ent": round(norm_ent, 4),
        "peak_ratio": round(peak_ratio, 2),
        "n_ts_intervals": len(ts_intervals),
    }
    return chunk_smooth, per_layer_tok_scores, meta


# =============================================================================
# Stage B: Strictly Ascending Top-k In-Manifold Compact Gather
# =============================================================================

@torch.no_grad()
def build_qdenoise_kv_view(
    orig_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    full_layers: Sequence[int],
    otok: Sequence[torch.Tensor],
    oscr: Sequence[torch.Tensor],
    tok2chunk: torch.Tensor,
    prefix_len: int,
    n_rec: int,
    chunk_smooth: torch.Tensor,
    keep_ratio: float = 0.10,
    min_old_trigger: int = 2048,
    min_keep_tokens: int = 512,
    compression_ratio: Optional[float] = None,
    min_cr_trigger: float = 0.0,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], bool, dict]:
    """Build a compact-gather denoised KV cache view for Stage B read pass.

    Preserves 100% of Prefix (``0:P``) and 100% of Recent Window
    (``P+no : P+no+n_rec``), and gathers the Top-k old-memory entries per KV
    head in strictly ascending temporal order without altering original 3D
    MRoPE keys or values.
    """
    P = int(prefix_len)
    nC = int(chunk_smooth.shape[0])
    max_no = max((int(otok[j].shape[1]) for j in range(len(full_layers))), default=0)
    if max_no <= int(min_old_trigger):
        return (
            {li: orig_kv[li] for li in full_layers},
            False,
            {"triggered": False, "kept_old": max_no, "reason": "below_min_old"},
        )
    if (
        float(min_cr_trigger) > 0.0
        and compression_ratio is not None
        and float(compression_ratio) < float(min_cr_trigger)
    ):
        return (
            {li: orig_kv[li] for li in full_layers},
            False,
            {
                "triggered": False,
                "kept_old": max_no,
                "reason": "below_min_cr",
                "cr": round(float(compression_ratio), 3),
            },
        )

    new_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    kept_counts: List[int] = []
    for j, li in enumerate(full_layers):
        K, V = orig_kv[li]
        no = int(otok[j].shape[1])
        if no <= int(min_old_trigger):
            new_kv[li] = (K, V)
            kept_counts.append(no)
            continue

        Hk = K.shape[1]
        D = K.shape[3]
        device = K.device
        k_keep = max(int(min_keep_tokens), min(no, int(round(float(keep_ratio) * no))))
        if k_keep >= no:
            new_kv[li] = (K, V)
            kept_counts.append(no)
            continue

        c_idx = tok2chunk[otok[j]].clamp(0, nC - 1)
        tok_s = chunk_smooth[c_idx]

        # Deterministic tie-breaker using native Eq. (1) write score inside tied chunks
        os_j = oscr[j].float()
        os_max = os_j.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        s_max = tok_s.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        tok_s = tok_s + (1e-4 * s_max) * (os_j / os_max)

        ki = tok_s.topk(k_keep, dim=1).indices
        ki = ki.sort(dim=1).values  # strictly ascending temporal order

        pref_idx = torch.arange(P, device=device)[None].expand(Hk, -1)
        old_idx = P + ki
        rec_idx = (P + no + torch.arange(n_rec, device=device))[None].expand(Hk, -1)
        cols = torch.cat([pref_idx, old_idx, rec_idx], dim=1)

        ix = cols[None, :, :, None].expand(1, Hk, -1, D)
        K_new = torch.gather(K, 2, ix)
        V_new = torch.gather(V, 2, ix)
        new_kv[li] = (K_new, V_new)
        kept_counts.append(k_keep)

    return (
        new_kv,
        True,
        {"triggered": True, "kept_old": kept_counts, "keep_ratio": round(float(keep_ratio), 4)},
    )


@torch.no_grad()
def build_qdenoise_soft_bias(
    full_layers: Sequence[int],
    otok: Sequence[torch.Tensor],
    tok2chunk: torch.Tensor,
    prefix_len: int,
    chunk_smooth: torch.Tensor,
    top_keep_frac: float = 0.15,
    peak_boost_frac: float = 0.05,
    suppress_neg: float = -3.0,
    peak_pos: float = 0.5,
    min_old_trigger: int = 2048,
    compression_ratio: Optional[float] = None,
    min_cr_trigger: float = 0.0,
) -> Tuple[Optional[Dict[int, Tuple[int, torch.Tensor]]], bool]:
    """Build fixed-config three-tier soft logit attenuation map (zero hard deletion).

    Bottom ``1 - top_keep_frac`` old-memory tokens receive ``suppress_neg`` (-3.0);
    top ``peak_boost_frac`` tokens receive ``+peak_pos`` (+0.5); the middle band
    receives 0.0. Prefix and recent window are 100% untouched.
    """
    P = int(prefix_len)
    nC = int(chunk_smooth.shape[0])
    max_no = max((int(otok[j].shape[1]) for j in range(len(full_layers))), default=0)
    if max_no <= int(min_old_trigger):
        return None, False
    if (
        float(min_cr_trigger) > 0.0
        and compression_ratio is not None
        and float(compression_ratio) < float(min_cr_trigger)
    ):
        return None, False

    bmap: Dict[int, Tuple[int, torch.Tensor]] = {}
    for j, li in enumerate(full_layers):
        no = int(otok[j].shape[1])
        if no <= int(min_old_trigger):
            continue
        c_idx = tok2chunk[otok[j]].clamp(0, nC - 1)
        tok_s = chunk_smooth[c_idx].float()
        Hk = tok_s.shape[0]
        k_keep = max(1, min(no, int(round(float(top_keep_frac) * no))))
        k_peak = max(1, min(k_keep, int(round(float(peak_boost_frac) * no))))

        bh = torch.full((Hk, no), float(suppress_neg), dtype=torch.float32, device=tok_s.device)
        keep_idx = tok_s.topk(k_keep, dim=1).indices
        bh.scatter_(1, keep_idx, 0.0)
        if peak_pos > 0.0:
            peak_idx = tok_s.topk(k_peak, dim=1).indices
            bh.scatter_(1, peak_idx, float(peak_pos))
        bmap[int(li)] = (P, bh)

    return (bmap if bmap else None), bool(bmap)


# =============================================================================
# Zero Model-Specific Tuning: Closed-Form Bayesian Log-Prior Q-Denoise
# (bayes_kl_gated / bayes_logprior)
# =============================================================================

def select_mid_depth_judge_layers(
    full_layers: Sequence[int],
    old_lens: Sequence[int],
    num_hidden_layers: int,
    depth_low: float = 0.35,
    depth_high: float = 0.70,
) -> List[int]:
    """Automatically select mid-depth active full-attention storage layers.

    Uses 1-based relative depth ``d(l) = (l + 1) / num_hidden_layers``:
      - Selects all active full-attention storage layers (``old_len > 0``) with
        ``d(l) in [depth_low, depth_high]`` (default ``[0.35, 0.70]``).
      - If none fall in the window, selects the non-first active storage layer
        closest to 0.5 (or the sole active storage layer if only 1 exists).
    """
    assert int(num_hidden_layers) >= 1, num_hidden_layers
    active = [int(li) for li, no in zip(full_layers, old_lens) if int(no) > 0]
    if not active:
        return []
    nl_tot = float(num_hidden_layers)
    selected = [li for li in active if float(depth_low) <= ((li + 1) / nl_tot) <= float(depth_high)]
    if selected:
        return selected
    pool = active[1:] if len(active) > 1 else active
    best = min(pool, key=lambda li: (abs(((li + 1) / nl_tot) - 0.5), -li))
    return [best]


@torch.no_grad()
def orthogonal_denoise_attention(
    p_cnt: torch.Tensor,
    p_tmpl: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form per-KV-head least-squares orthogonal projection removing common-mode sinks.

    For each KV head ``g``:
        ``lambda*_g = <p_cnt[g], p_tmpl[g]> / (||p_tmpl[g]||_2^2 + eps)``
        ``r[g]      = max(0, p_cnt[g] - lambda*_g * p_tmpl[g])``
    """
    pc = p_cnt.float().clamp_min(0.0)
    pt = p_tmpl.float().clamp_min(0.0)
    num = (pc * pt).sum(dim=-1, keepdim=True)
    den = (pt * pt).sum(dim=-1, keepdim=True) + float(eps)
    lam = (num / den).clamp_min(0.0)
    r = (pc - lam * pt).clamp_min(0.0)
    return r, lam


@torch.no_grad()
def build_paramfree_chunk_timeline(
    probe_stats_by_layer: Dict[int, Dict[str, torch.Tensor]],
    judge_layers: Sequence[int],
    otok_by_layer: Dict[int, torch.Tensor],
    tok2chunk: torch.Tensor,
    nC: int,
    merge_mode: str = "max_last_avg",
    density_power: float = 0.5,
    smooth_radius: int = 6,
    ts_intervals: Sequence[Tuple[float, float]] = (),
    ts_pad_sec: float = 20.0,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, dict]:
    """Build closed-form 1-second chunk relevance timeline with orthogonal projection and KL weighting."""
    device = tok2chunk.device
    layer_dists: Dict[int, torch.Tensor] = {}
    layer_kls: Dict[int, float] = {}
    layer_lams: Dict[int, float] = {}
    log_nC = math.log(float(max(2, nC)))

    for li in judge_layers:
        st = probe_stats_by_layer.get(int(li))
        otok_li = otok_by_layer.get(int(li))
        if st is None or otok_li is None or int(otok_li.shape[1]) == 0:
            continue

        if merge_mode == "max_last_avg":
            p_cnt = 0.5 * (st["p_cnt_max"] + st["p_last"])
        elif merge_mode == "mean_last_avg":
            p_cnt = 0.5 * (st["p_cnt_mean"] + st["p_last"])
        elif merge_mode == "cnt_max_only":
            p_cnt = st["p_cnt_max"]
        else:
            raise ValueError(f"Unknown merge_mode: {merge_mode}")

        r_l, lam_l = orthogonal_denoise_attention(p_cnt, st["p_tmpl"], eps=eps)
        layer_lams[int(li)] = round(float(lam_l.mean().item()), 4)

        c_idx = tok2chunk[otok_li].clamp(0, nC - 1).reshape(-1)
        vals = r_l.reshape(-1)
        csum = torch.zeros(nC, dtype=torch.float32, device=device)
        ccnt = torch.zeros(nC, dtype=torch.float32, device=device)
        csum.scatter_add_(0, c_idx, vals)
        ccnt.scatter_add_(0, c_idx, torch.ones_like(vals))

        if density_power > 0.0:
            cscr = csum / (ccnt.pow(float(density_power)) + 1.0)
        else:
            cscr = csum

        tot = float(cscr.sum().item())
        if tot > eps and nC > 1:
            p_l = cscr / tot
            nz = p_l > 0.0
            ent_l = -float((p_l[nz] * p_l[nz].log()).sum().item())
            kl_l = max(0.0, log_nC - ent_l)
        else:
            p_l = torch.full((nC,), 1.0 / float(max(1, nC)), dtype=torch.float32, device=device)
            kl_l = 0.0

        layer_dists[int(li)] = p_l
        layer_kls[int(li)] = round(kl_l, 5)

    if not layer_dists:
        unif = torch.full((nC,), 1.0 / float(max(1, nC)), dtype=torch.float32, device=device)
        return unif, {
            "layer_kls": {},
            "layer_weights": {},
            "layer_lambdas": {},
            "chunk_norm_ent": 1.0,
            "chunk_kl_nats": 0.0,
            "chunk_peak_ratio": 1.0,
            "n_ts_intervals": len(ts_intervals),
        }

    # Automatic KL-sharpness normalization across selected judge layers
    kl_eps = 1e-8
    kl_sum = sum(layer_kls[li] + kl_eps for li in layer_dists)
    layer_weights = {li: (layer_kls[li] + kl_eps) / kl_sum for li in layer_dists}

    chunk_score = torch.zeros(nC, dtype=torch.float32, device=device)
    for li, p_l in layer_dists.items():
        chunk_score = chunk_score + float(layer_weights[li]) * p_l

    # Symmetric triangular temporal neighborhood smoothing over [-R, +R] seconds
    R = int(smooth_radius)
    if R > 0 and nC > 1:
        offs = torch.arange(-R, R + 1, dtype=torch.float32, device=device)
        kern = (1.0 - offs.abs() / float(R + 1)).clamp_min(0.0)
        kern = kern / kern.sum()
        x_pad = F.pad(chunk_score.view(1, 1, nC), (R, R), mode="replicate")
        chunk_smooth = F.conv1d(x_pad, kern.view(1, 1, -1)).view(nC).clamp_min(0.0)
    else:
        chunk_smooth = chunk_score.clamp_min(0.0)

    s_tot = float(chunk_smooth.sum().item())
    if s_tot > eps and nC > 1:
        p_c = chunk_smooth / s_tot
        nz = p_c > 0.0
        ent_c = -float((p_c[nz] * p_c[nz].log()).sum().item())
        kl_c = max(0.0, log_nC - ent_c)
        norm_ent_c = max(0.0, min(1.0, ent_c / log_nC))
        peak_ratio_c = float(p_c.max().item() * float(nC))
    else:
        kl_c = 0.0
        norm_ent_c = 1.0
        peak_ratio_c = 1.0

    # Explicit timestamp anchor protection (when question explicitly names timestamps)
    if ts_intervals:
        boost_val = max(float(chunk_smooth.max().item()) * 1.5, 1e-4)
        t_axis = torch.arange(nC, dtype=torch.float32, device=device)
        ts_mask = torch.zeros(nC, dtype=torch.bool, device=device)
        for ta, tb in ts_intervals:
            ts_mask |= (t_axis >= float(ta) - float(ts_pad_sec)) & (t_axis <= float(tb) + float(ts_pad_sec))
        if ts_mask.any():
            chunk_smooth = torch.where(ts_mask, chunk_smooth + boost_val, chunk_smooth)

    meta = {
        "layer_kls": layer_kls,
        "layer_weights": {li: round(w, 4) for li, w in layer_weights.items()},
        "layer_lambdas": layer_lams,
        "chunk_norm_ent": round(norm_ent_c, 4),
        "chunk_kl_nats": round(kl_c, 4),
        "chunk_peak_ratio": round(peak_ratio_c, 2),
        "n_ts_intervals": len(ts_intervals),
    }
    return chunk_smooth, meta


def compute_continuous_cr_scale(
    compression_ratio: float,
    cr_bypass: float = 1.2,
    cr_full: float = 10.0,
) -> float:
    """Continuous C0 step-free scaling factor ``s(CR) in [0, 1]`` driven by ``log(CR)``.

    - ``CR <= cr_bypass`` (1.2): exact ``0.0`` -> zero-overhead bypass on un-evicted clips.
    - ``cr_bypass < CR < cr_full``: grows smoothly as ``log(CR / 1.2) / log(10.0 / 1.2)``.
    - ``CR >= cr_full`` (10.0): saturates smoothly at ``1.0``.
    """
    cr = float(compression_ratio)
    lo = max(1.0, float(cr_bypass))
    hi = max(lo + 1e-6, float(cr_full))
    if cr <= lo:
        return 0.0
    val = math.log(cr / lo) / math.log(hi / lo)
    return max(0.0, min(1.0, val))


@torch.no_grad()
def _token_prior_and_sharpness(
    chunk_smooth: torch.Tensor,
    otok_j: torch.Tensor,
    tok2chunk: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map ``chunk_smooth`` onto layer ``j``'s old tokens -> ``(pi_q, kl_nats, g_eff)``."""
    nC = int(chunk_smooth.shape[0])
    Hk, no = otok_j.shape
    device = otok_j.device
    if no <= 1:
        pi_q = torch.ones((Hk, no), dtype=torch.float32, device=device)
        z = torch.zeros((Hk, 1), dtype=torch.float32, device=device)
        return pi_q, z, z

    c_idx = tok2chunk[otok_j].clamp(0, nC - 1)
    raw = chunk_smooth[c_idx].float().clamp_min(0.0)
    row_sum = raw.sum(dim=1, keepdim=True)
    unif = torch.full((Hk, no), 1.0 / float(no), dtype=torch.float32, device=device)
    pi_q = torch.where(row_sum > eps, raw / row_sum.clamp_min(eps), unif)

    log_no = math.log(float(no))
    ent = -(pi_q * pi_q.clamp_min(1e-30).log()).sum(dim=1, keepdim=True)
    kl_nats = (log_no - ent).clamp_min(0.0)
    g_eff = (1.0 - torch.exp(-kl_nats)).clamp(0.0, 1.0)
    return pi_q, kl_nats, g_eff


@torch.no_grad()
def build_bayes_logprior_bias(
    full_layers: Sequence[int],
    otok: Sequence[torch.Tensor],
    tok2chunk: torch.Tensor,
    prefix_len: int,
    chunk_smooth: torch.Tensor,
    compression_ratio: float,
    kl_gated: bool = False,
    unif_mix_alpha: float = 0.05,
    bias_clamp: float = 3.0,
    cr_bypass: float = 1.2,
    cr_full: float = 10.0,
) -> Tuple[Optional[Dict[int, Tuple[int, torch.Tensor]]], bool, dict]:
    """Build closed-form Bayesian log-prior attention bias (``bayes_logprior`` / ``bayes_kl_gated``).

    Zero hard token deletion; 100% of prompt prefix and recent window remain untouched:
        ``pi_tilde(m) = (1 - alpha) * pi_q(m) + alpha * (1 / n_old)``
        ``llr(m)      = clip(log(pi_tilde(m) / (1 / n_old)), -bias_clamp, +bias_clamp)``
        ``Delta_z(m)  = s(CR) * g_eff(q) * llr(m)``  (with ``g_eff = 1`` if ``not kl_gated``)
    """
    P = int(prefix_len)
    s_cr = compute_continuous_cr_scale(compression_ratio, cr_bypass=cr_bypass, cr_full=cr_full)
    if s_cr <= 0.0:
        return None, False, {"triggered": False, "reason": "cr_bypass", "cr_scale": 0.0, "g_eff_mean": 0.0}

    alpha = max(1e-4, min(0.5, float(unif_mix_alpha)))
    b_max = float(bias_clamp)
    bmap: Dict[int, Tuple[int, torch.Tensor]] = {}
    g_vals: List[float] = []
    kl_vals: List[float] = []
    min_b, max_b = 0.0, 0.0

    for j, li in enumerate(full_layers):
        no = int(otok[j].shape[1])
        if no <= 1:
            continue
        pi_q, kl_nats, g_eff = _token_prior_and_sharpness(chunk_smooth, otok[j], tok2chunk)
        ratio = (1.0 - alpha) * (pi_q * float(no)) + alpha
        llr = torch.log(ratio.clamp_min(1e-12))
        if b_max > 0.0:
            llr = llr.clamp(min=-b_max, max=b_max)

        if kl_gated:
            bh = (s_cr * g_eff) * llr
        else:
            bh = s_cr * llr

        bmap[int(li)] = (P, bh)
        g_vals.append(float(g_eff.mean().item()))
        kl_vals.append(float(kl_nats.mean().item()))
        min_b = min(min_b, float(bh.min().item()))
        max_b = max(max_b, float(bh.max().item()))

    if not bmap:
        return None, False, {
            "triggered": False,
            "reason": "no_active_old",
            "cr_scale": round(s_cr, 4),
            "g_eff_mean": 0.0,
        }

    return bmap, True, {
        "triggered": True,
        "cr_scale": round(s_cr, 4),
        "kl_gated": bool(kl_gated),
        "g_eff_mean": round(sum(g_vals) / len(g_vals), 4),
        "tok_kl_nats": round(sum(kl_vals) / len(kl_vals), 4),
        "bias_min": round(min_b, 3),
        "bias_max": round(max_b, 3),
    }


# =============================================================================
# Stage A Probe & Stage B Soft-Bias Controller + End-to-End Read Helper
# =============================================================================

class QDenoiseProbeController:
    """Lightweight opt-in attention interceptor for Stage A probing and Stage B soft bias.

    When ``active`` and ``bias_active`` are False (default), callers take a
    single boolean branch and dispatch immediately to the untouched upstream
    attention path.
    """

    def __init__(self):
        self.active: bool = False
        self.judge_layers: set = set()
        self.stop_layer: int = -1
        self.prefix_len: int = 0
        self.n_old_map: Dict[int, int] = {}
        self.content_len: int = 1
        self.topk_q: int = 4
        self.stats: Dict[int, Dict[str, torch.Tensor]] = {}
        self.bias_active: bool = False
        self.bias_map: Dict[int, Tuple[int, torch.Tensor]] = {}

    def start(
        self,
        judge_weights: Sequence[Tuple[int, float]],
        prefix_len: int,
        n_old_map: Dict[int, int],
        content_len: int,
        topk_q: int = 4,
    ) -> None:
        self.judge_layers = {int(li) for li, _ in judge_weights}
        self.stop_layer = max(self.judge_layers) if self.judge_layers else -1
        self.prefix_len = int(prefix_len)
        self.n_old_map = {int(k): int(v) for k, v in n_old_map.items()}
        self.content_len = int(content_len)
        self.topk_q = int(topk_q)
        self.stats = {}
        self.active = True

    def stop(self) -> Dict[int, Dict[str, torch.Tensor]]:
        out = dict(self.stats)
        self.active = False
        self.stats = {}
        self.judge_layers = set()
        self.stop_layer = -1
        return out

    def set_bias(self, bias_map: Optional[Dict[int, Tuple[int, torch.Tensor]]]) -> None:
        self.bias_map = dict(bias_map) if bias_map else {}
        self.bias_active = bool(self.bias_map)

    def clear_bias(self) -> None:
        self.bias_active = False
        self.bias_map = {}

    def has_bias(self, layer_idx: Optional[int]) -> bool:
        return self.bias_active and (layer_idx in self.bias_map)

    def handle_attention(
        self,
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sdpa_fn: Callable,
        scaling: Optional[float] = None,
    ):
        """Record differential probe stats on judge layers and early-stop at ``stop_layer``."""
        li = getattr(module, "layer_idx", None)
        sc = scaling if scaling is not None else getattr(module, "scaling", query.shape[-1] ** -0.5)
        if li in self.judge_layers:
            no = int(self.n_old_map.get(li, 0))
            if no > 0:
                self.stats[li] = compute_probe_token_stats(
                    query,
                    key,
                    scaling=float(sc),
                    prefix_len=self.prefix_len,
                    n_old=no,
                    content_len=self.content_len,
                    topk_q=self.topk_q,
                )
        if li == self.stop_layer:
            raise QDenoiseProbeStop()

        nq, nk = query.shape[2], key.shape[2]
        nc = nk - nq
        i = torch.arange(nq, device=query.device)[:, None]
        j = torch.arange(nk, device=query.device)[None, :]
        m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(
            j > nc + i, float("-inf")
        )
        return sdpa_fn(
            module,
            query,
            key,
            value,
            m.to(query.dtype)[None, None],
            dropout=0.0,
            scaling=sc,
            is_causal=False,
        )

    def handle_bias_attention(
        self,
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sdpa_fn: Callable,
        scaling: Optional[float] = None,
    ):
        """Apply per-KV-head read-side attention logit bias on stored old-memory columns."""
        li = getattr(module, "layer_idx", None)
        sc = scaling if scaling is not None else getattr(module, "scaling", query.shape[-1] ** -0.5)
        nq, nk = query.shape[2], key.shape[2]
        nc = nk - nq
        Hq, Hk = query.shape[1], key.shape[1]
        rep = Hq // Hk
        i = torch.arange(nq, device=query.device)[:, None]
        j = torch.arange(nk, device=query.device)[None, :]
        m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(
            j > nc + i, float("-inf")
        )
        s0, Bh = self.bias_map[li]
        no = Bh.shape[1]
        M = m[None].repeat(Hq, 1, 1)
        M[:, :, s0 : s0 + no] += Bh.float().repeat_interleave(rep, dim=0)[:, None, :]
        return sdpa_fn(
            module,
            query,
            key,
            value,
            M.to(query.dtype)[None],
            dropout=0.0,
            scaling=sc,
            is_causal=False,
        )


def _infer_num_hidden_layers(lm, full_layers: Sequence[int], num_hidden_layers: Optional[int]) -> int:
    if num_hidden_layers is not None:
        return int(num_hidden_layers)
    layers_attr = getattr(lm, "layers", None)
    if layers_attr is not None:
        try:
            return len(layers_attr)
        except TypeError:
            pass
    cfg_attr = getattr(lm, "config", None)
    if cfg_attr is not None and getattr(cfg_attr, "num_hidden_layers", None) is not None:
        return int(cfg_attr.num_hidden_layers)
    return (max(int(li) for li in full_layers) + 1) if full_layers else 1


@torch.no_grad()
def read_with_qdenoise(
    cfg: QDenoiseConfig,
    controller: QDenoiseProbeController,
    lm,
    emb,
    cache,
    mp: int,
    sid: torch.Tensor,
    content_len: int,
    full_layers: Sequence[int],
    lay: Sequence[dict],
    otok: Sequence[torch.Tensor],
    oscr: Sequence[torch.Tensor],
    tok2chunk: torch.Tensor,
    nC: int,
    total_streamed_tokens: int,
    kv_of_fn: Callable,
    set_kv_fn: Callable,
    lin_states_fn: Callable,
    set_lin_fn: Callable,
    base_read_fn: Callable,
    question_stem: str = "",
    num_hidden_layers: Optional[int] = None,
):
    """Run opt-in Q-Denoise read (CR Gate -> Stage A half-depth probe -> Stage B read).

    Supports ``cfg.mode`` in ``("hard", "soft", "bayes_kl_gated", "bayes_logprior")``.
    When ``cfg.enabled`` is False or the causal gate bypasses the stream,
    executes ``base_read_fn(cache, mp, sid)`` directly with zero extra forward
    calls and zero cache mutation.
    """
    if not cfg.enabled:
        return base_read_fn(cache, mp, sid)
    if cfg.mode not in VALID_QDENOISE_MODES:
        raise ValueError(f"Unknown QDenoiseConfig.mode={cfg.mode!r}; expected one of {VALID_QDENOISE_MODES}")

    is_bayes = cfg.mode in ("bayes_kl_gated", "bayes_logprior")
    old_lens = [int(d["old"]) for d in lay]
    max_old = max(old_lens, default=0)
    n_rec = int(lay[0]["rec"]) if lay else 0

    if is_bayes:
        cr = compute_stream_compression_ratio(total_streamed_tokens, max_old, n_rec)
        if compute_continuous_cr_scale(cr, cr_bypass=cfg.cr_bypass, cr_full=cfg.cr_full) <= 0.0:
            return base_read_fn(cache, mp, sid)
        nl_tot = _infer_num_hidden_layers(lm, full_layers, num_hidden_layers)
        judge_layers = select_mid_depth_judge_layers(
            full_layers,
            old_lens,
            num_hidden_layers=nl_tot,
            depth_low=cfg.depth_low,
            depth_high=cfg.depth_high,
        )
        if not judge_layers:
            return base_read_fn(cache, mp, sid)
        judge_weights = [(li, 1.0) for li in judge_layers]
    else:
        trig, cr, _ = should_trigger_qdenoise(
            lay=lay,
            total_streamed_tokens=total_streamed_tokens,
            min_old_trigger=cfg.min_old_trigger,
            min_cr_trigger=cfg.min_cr_trigger,
        )
        if not trig:
            return base_read_fn(cache, mp, sid)
        judge_weights = select_judge_layer_weights(full_layers, lay)
        if not judge_weights:
            return base_read_fn(cache, mp, sid)
        judge_layers = [li for li, _ in judge_weights]

    st = lin_states_fn(cache)
    orig_kv = kv_of_fn(cache)
    n_old_map = {int(full_layers[j]): int(lay[j]["old"]) for j in range(len(full_layers))}
    prefix_len = int(lay[0]["P"])

    # Stage A: half-depth probe stopping immediately at deepest judge layer
    controller.start(
        judge_weights=judge_weights,
        prefix_len=prefix_len,
        n_old_map=n_old_map,
        content_len=content_len,
        topk_q=cfg.topk_q,
    )
    try:
        L = len(sid)
        e = emb(sid[None])
        p = (int(mp) + 1 + torch.arange(L, device=sid.device)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
    except QDenoiseProbeStop:
        pass
    finally:
        probe_stats = controller.stop()
        set_kv_fn(cache, orig_kv)
        set_lin_fn(cache, st)

    if not probe_stats:
        return base_read_fn(cache, mp, sid)

    otok_by_layer = {int(full_layers[j]): otok[j] for j in range(len(full_layers))}
    ts_intervals = (
        parse_explicit_timestamps(question_stem, max_sec=float(nC))
        if cfg.use_timestamp_anchor
        else []
    )

    if is_bayes:
        chunk_smooth, _ = build_paramfree_chunk_timeline(
            probe_stats_by_layer=probe_stats,
            judge_layers=judge_layers,
            otok_by_layer=otok_by_layer,
            tok2chunk=tok2chunk,
            nC=nC,
            merge_mode="max_last_avg",
            density_power=cfg.density_power,
            smooth_radius=cfg.smooth_radius,
            ts_intervals=ts_intervals,
            ts_pad_sec=cfg.ts_pad_sec,
        )
        bmap, bias_trig, _ = build_bayes_logprior_bias(
            full_layers=full_layers,
            otok=otok,
            tok2chunk=tok2chunk,
            prefix_len=prefix_len,
            chunk_smooth=chunk_smooth,
            compression_ratio=cr,
            kl_gated=(cfg.mode == "bayes_kl_gated"),
            unif_mix_alpha=cfg.unif_mix_alpha,
            bias_clamp=cfg.bias_clamp,
            cr_bypass=cfg.cr_bypass,
            cr_full=cfg.cr_full,
        )
        if not bias_trig or not bmap:
            return base_read_fn(cache, mp, sid)

        controller.set_bias(bmap)
        try:
            return base_read_fn(cache, mp, sid)
        finally:
            controller.clear_bias()
            set_kv_fn(cache, orig_kv)
            set_lin_fn(cache, st)

    chunk_smooth, _, _ = build_chunk_relevance_timeline(
        probe_stats_by_layer=probe_stats,
        judge_layer_weights=judge_weights,
        otok_by_layer=otok_by_layer,
        tok2chunk=tok2chunk,
        nC=nC,
        lam_diff=cfg.lam_diff,
        w_topk=cfg.w_topk,
        w_last=cfg.w_last,
        density_power=cfg.density_power,
        smooth_radius=cfg.smooth_radius,
        ts_intervals=ts_intervals,
        ts_pad_sec=cfg.ts_pad_sec,
    )

    if cfg.mode == "soft":
        bmap, bias_trig = build_qdenoise_soft_bias(
            full_layers=full_layers,
            otok=otok,
            tok2chunk=tok2chunk,
            prefix_len=prefix_len,
            chunk_smooth=chunk_smooth,
            top_keep_frac=cfg.soft_top_keep_frac,
            peak_boost_frac=cfg.soft_peak_boost_frac,
            suppress_neg=cfg.soft_suppress_neg,
            peak_pos=cfg.soft_peak_pos,
            min_old_trigger=cfg.min_old_trigger,
            compression_ratio=cr,
            min_cr_trigger=cfg.min_cr_trigger,
        )
        if not bias_trig or not bmap:
            return base_read_fn(cache, mp, sid)

        controller.set_bias(bmap)
        try:
            return base_read_fn(cache, mp, sid)
        finally:
            controller.clear_bias()
            set_kv_fn(cache, orig_kv)
            set_lin_fn(cache, st)

    kv_view, view_trig, _ = build_qdenoise_kv_view(
        orig_kv=orig_kv,
        full_layers=full_layers,
        otok=otok,
        oscr=oscr,
        tok2chunk=tok2chunk,
        prefix_len=prefix_len,
        n_rec=n_rec,
        chunk_smooth=chunk_smooth,
        keep_ratio=cfg.keep_ratio,
        min_old_trigger=cfg.min_old_trigger,
        min_keep_tokens=cfg.min_keep_tokens,
        compression_ratio=cr,
        min_cr_trigger=cfg.min_cr_trigger,
    )
    if not view_trig:
        return base_read_fn(cache, mp, sid)

    # Stage B: full read pass on the in-manifold compact-gathered KV view
    set_kv_fn(cache, kv_view)
    try:
        return base_read_fn(cache, mp, sid)
    finally:
        set_kv_fn(cache, orig_kv)
        set_lin_fn(cache, st)
