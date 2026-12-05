"""Training-free read-side mid-depth differential KV denoising (Q-Denoise)
and causal online compression-ratio gating (CR Gate) for Later-Use Memory.

Pure PyTorch + Python stdlib (zero import-time model loading) so all operators
can be unit-tested on CPU and opted into from ``m150.py`` / ``m153.py``.

Design invariants:
  - Strictly read-side and training-free: zero write-side changes, zero KV
    budget overflow (``over_base_max == 0``), zero trained parameters.
  - Strictly in-manifold: retained old-memory entries are gathered verbatim in
    strictly ascending temporal order with exact original 3D MRoPE keys and
    values; 100% of the prompt prefix and 100% of the recent window are kept.
  - Purely causal gating: ``CR = L_stream / max(1, L_old + L_rec)`` uses only
    the streaming model's own online token counter and current active cache
    length (zero dataset labels, zero external metadata). When ``CR < tau_cr``
    or ``L_old <= min_old_trigger``, Q-Denoise is bypassed with zero extra
    forward calls and bit-identical baseline outputs.
"""

from dataclasses import dataclass
import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


class QDenoiseProbeStop(Exception):
    """Sentinel raised right after the deepest judge layer in Stage A probe."""


@dataclass
class QDenoiseConfig:
    """Configuration for opt-in read-side Q-Denoise + causal CR Gate."""

    enabled: bool = False
    keep_ratio: float = 0.10
    min_cr_trigger: float = 10.0
    min_old_trigger: int = 2048
    min_keep_tokens: int = 512
    topk_q: int = 4
    lam_diff: float = 1.0
    w_topk: float = 0.65
    w_last: float = 0.35
    density_power: float = 0.5
    smooth_radius: int = 6
    ts_pad_sec: float = 20.0
    use_timestamp_anchor: bool = True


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


# =============================================================================
# Stage A Probe Attention Controller & End-to-End Read Helper
# =============================================================================

class QDenoiseProbeController:
    """Lightweight opt-in attention interceptor for Stage A half-depth probing.

    When ``active`` is False (default), callers take a single boolean branch
    and dispatch immediately to the untouched upstream attention path.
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
):
    """Run opt-in Q-Denoise read (CR Gate -> Stage A half-depth probe -> Stage B gather).

    When ``cfg.enabled`` is False or either causal trigger guard rejects the
    stream, executes ``base_read_fn(cache, mp, sid)`` directly with zero extra
    forward calls and zero cache mutation.
    """
    if not cfg.enabled:
        return base_read_fn(cache, mp, sid)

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

    st = lin_states_fn(cache)
    orig_kv = kv_of_fn(cache)
    n_old_map = {int(full_layers[j]): int(lay[j]["old"]) for j in range(len(full_layers))}
    prefix_len = int(lay[0]["P"])
    n_rec = int(lay[0]["rec"])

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
