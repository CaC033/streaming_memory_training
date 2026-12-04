"""Training-free read-side and write-side optimizations for Later-Use Memory.

This module is pure PyTorch with zero import-time model loading so it can be
imported and unit-tested on CPU without checkpoints or GPUs.

Implemented components (all opt-in / default-off in callers):
  1. Read-side 3D MRoPE temporal compaction (`proportional` and `monotonic`, s=2):
     Applies an identical shift delta_t across all three MRoPE axes (t, h, w) so
     within-frame 2D spatial offsets (h - t, w - t) stay strictly invariant while
     shrinking large temporal gaps created by eviction.
  2. Read-side cross-head Soft-Focus attention bias:
     Uses a short [prefix | recent] probe pass to score 32 uniform temporal blocks
     of retained old memory (top-25% mean per block, cross-head Z-score shared
     ranking) and applies gentle +1.2 / -0.8 logit bias without dropping entries.
  3. Write-side exact single-pass CUDA LSE reconstruction:
     Reconstructs the unmasked full-cache softmax denominator via the exact identity
       LSE_unmasked = logaddexp(LSE_causal, LSE_upper_tri)
     using causal LSE returned from fused efficient attention plus only the small
     within-chunk strictly-future upper triangle, preserving per-KV-head indexing
     and falling back safely when native CUDA LSE is unavailable.
"""

from contextlib import contextmanager
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


def rotate_keys_3d(
    keys: torch.Tensor,
    delta_3d: torch.Tensor,
    rotary_emb_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    apply_rope_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
    ],
) -> torch.Tensor:
    """Apply an incremental 3D MRoPE rotation to post-RoPE keys.

    Args:
        keys: Post-RoPE key tensor of shape (1, H, N, D).
        delta_3d: Integer position delta of shape (3, N) (shared across heads)
            or (3, H, N) (per KV head).
        rotary_emb_fn: Model rotary embedding callable accepting (x, pos_3d)
            where pos_3d has shape (3, 1, N) and returning (cos, sin).
        apply_rope_fn: RoPE application callable returning (q_rot, k_rot).

    Returns:
        Rotated key tensor of shape (1, H, N, D) with the same dtype as ``keys``.
    """
    if keys.shape[2] == 0:
        return keys
    device = keys.device
    delta_dev = delta_3d.to(device)
    if delta_dev.dim() == 2:
        kf = keys.float()
        cos, sin = rotary_emb_fn(kf, delta_dev[:, None, :])
        _, k_rot = apply_rope_fn(kf, kf, cos.float(), sin.float())
        return k_rot.to(keys.dtype)
    if delta_dev.dim() == 3:
        n_heads = keys.shape[1]
        if delta_dev.shape[1] != n_heads:
            raise ValueError(f"Expected delta_3d head dim {n_heads}, got {delta_dev.shape[1]}")
        out = []
        for h in range(n_heads):
            kh = keys[:, h : h + 1, :, :].float()
            cos, sin = rotary_emb_fn(kh, delta_dev[:, h : h + 1, :])
            _, kr = apply_rope_fn(kh, kh, cos.float(), sin.float())
            out.append(kr.to(keys.dtype))
        return torch.cat(out, dim=1)
    raise ValueError(f"delta_3d must be 2D (3, N) or 3D (3, H, N), got shape {tuple(delta_3d.shape)}")


def compute_proportional_mrope_deltas(
    old_pos: torch.Tensor,
    prefix_len: int,
    target_span: int = 12288,
) -> Tuple[torch.Tensor, int]:
    """Compute span-preserving proportional 3D MRoPE position deltas.

    Preserves:
      - Exact within-frame 2D spatial offsets by shifting (t, h, w) identically by dt.
      - Non-decreasing temporal order per head via cumulative max.
      - Proportional video timeline geometry within [prefix_len, prefix_len + target_span].

    Args:
        old_pos: Original 3D positions of retained old-memory entries,
            shape (3, H, N) or (3, N).
        prefix_len: Length of the untouched prompt prefix.
        target_span: Target temporal span for compacted old memory.

    Returns:
        Tuple of (delta_3d with same shape as ``old_pos``, new_max_t).
    """
    if old_pos.numel() == 0:
        return torch.zeros_like(old_pos), int(prefix_len)

    squeeze_h = old_pos.dim() == 2
    pos3 = old_pos[:, None, :] if squeeze_h else old_pos
    _, n_heads, n_tok = pos3.shape
    t_old = pos3[0].float()

    t_min = float(t_old.min().item())
    t_max = float(t_old.max().item())
    orig_span = max(1.0, t_max - t_min)

    if orig_span <= float(target_span):
        t_new = torch.round((t_old - t_min) + float(prefix_len)).long()
    else:
        scale = float(target_span) / orig_span
        t_prop = float(prefix_len) + (t_old - t_min) * scale
        t_new = torch.round(t_prop).long()

    t_new = torch.cummax(t_new, dim=-1).values
    dt = t_new - pos3[0].long()
    delta_3d = dt[None, :, :].expand(3, n_heads, n_tok).contiguous()
    new_max_t = int(t_new.max().item())
    if squeeze_h:
        delta_3d = delta_3d[:, 0, :]
    return delta_3d, new_max_t


def compute_monotonic_mrope_deltas(
    orig_pos_3d: torch.Tensor,
    prefix_len: int,
    store_tok_idx: torch.Tensor,
    rec_tok_idx: torch.Tensor,
    time_stride: int = 2,
    preserve_gap_le: int = 4,
) -> Tuple[torch.Tensor, int]:
    """Compute monotonic stride 3D MRoPE deltas for one KV head.

    Keeps native intra-frame and adjacent-frame temporal steps (<= ``preserve_gap_le``)
    unchanged and caps larger eviction gaps to ``time_stride``. The exact same
    shift delta_t is applied to all three axes (t, h, w) so spatial relative
    offsets within every frame stay strictly unchanged.

    Args:
        orig_pos_3d: Full stream 3D positions of shape (3, total_stream_len).
        prefix_len: Number of leading prompt-prefix tokens kept unshifted.
        store_tok_idx: 1D long tensor of kept old-memory token indices for this head.
        rec_tok_idx: 1D long tensor of recent-window token indices.
        time_stride: Target temporal step for compressed eviction gaps (default 2).
        preserve_gap_le: Gaps <= this threshold are preserved verbatim (default 4).

    Returns:
        Tuple of (delta_all of shape (3, prefix_len + len(store) + len(rec)), new_mp).
    """
    device = orig_pos_3d.device
    pref_idx = torch.arange(prefix_len, device=device, dtype=torch.long)
    all_idx = torch.cat([pref_idx, store_tok_idx.to(device), rec_tok_idx.to(device)], dim=0)
    old_pos = orig_pos_3d[:, all_idx]

    if store_tok_idx.numel() + rec_tok_idx.numel() == 0:
        max_p = int(old_pos.max().item()) if old_pos.numel() > 0 else -1
        return torch.zeros_like(old_pos), max_p

    pref_max = int(old_pos[:, :prefix_len].max().item()) if prefix_len > 0 else -1
    tail_t = old_pos[0, prefix_len:]
    uniq_t, inv = torch.unique(tail_t, sorted=True, return_inverse=True)

    diffs = torch.zeros_like(uniq_t)
    if uniq_t.numel() > 1:
        raw_diffs = uniq_t[1:] - uniq_t[:-1]
        step_val = max(1, int(time_stride))
        capped = torch.where(
            raw_diffs <= int(preserve_gap_le),
            raw_diffs,
            torch.full_like(raw_diffs, step_val),
        )
        diffs[1:] = capped

    new_uniq_t = (pref_max + 1) + torch.cumsum(diffs, dim=0)
    shift_tail = new_uniq_t[inv] - tail_t

    delta_all = torch.zeros_like(old_pos)
    delta_all[:, prefix_len:] = shift_tail.unsqueeze(0).expand(3, -1)
    new_mp = int((old_pos + delta_all).max().item())
    return delta_all, new_mp


@torch.no_grad()
def build_compacted_kv_view(
    kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    full_layers: Sequence[int],
    orig_pos_3d: torch.Tensor,
    prefix_len: int,
    otok: Sequence[torch.Tensor],
    rtok: torch.Tensor,
    rot_keys_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    mode: str = "none",
    time_stride: int = 2,
    target_span: int = 12288,
    recent_gap: int = 4,
    orig_mp: Optional[int] = None,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]:
    """Build a read-side 3D MRoPE-compacted KV view without mutating the source cache.

    Args:
        kv_map: Mapping ``{layer_idx: (K, V)}`` for every layer in ``full_layers``.
        full_layers: Ordered list of full-attention layer indices matching ``otok``.
        orig_pos_3d: Stream 3D positions of shape (3, total_stream_len) or (3, 1, total_stream_len).
        prefix_len: Prefix token count ``P``.
        otok: Per-full-layer kept old-memory token indices, each of shape (Hkv, n_old).
        rtok: 1D long tensor of recent-window token indices of shape (n_rec,).
        rot_keys_fn: Callable ``(K, delta_3d) -> K_rot`` supporting (3, N) and (3, H, N) deltas.
        mode: One of ``"none"``, ``"monotonic"``, ``"proportional"``.
        time_stride: Gap stride for ``mode="monotonic"`` (default 2).
        target_span: Target temporal span for ``mode="proportional"`` (default 12288).
        recent_gap: Gap placed between compacted old memory and recent window in proportional mode.
        orig_mp: Original max position returned verbatim when ``mode="none"``.

    Returns:
        Tuple of (compacted_kv_map, new_max_pos).
    """
    pos3 = orig_pos_3d[:, 0, :] if orig_pos_3d.dim() == 3 else orig_pos_3d
    if mode == "none":
        mp_out = int(orig_mp) if orig_mp is not None else int(pos3.max().item())
        return {li: kv_map[li] for li in full_layers}, mp_out

    device = pos3.device
    rtok_dev = rtok.to(device)
    nrec = int(rtok_dev.numel())

    if mode == "proportional":
        rec_pos = pos3[:, rtok_dev] if nrec > 0 else torch.empty(3, 0, dtype=pos3.dtype, device=device)
        rec_t0 = int(rec_pos[0].min().item()) if nrec > 0 else int(prefix_len)

        old_deltas: Dict[int, torch.Tensor] = {}
        max_old_t = int(prefix_len)
        for j, li in enumerate(full_layers):
            no = int(otok[j].shape[1])
            if no == 0:
                continue
            old_p3 = pos3[:, otok[j].to(device)]
            d_old, m_t = compute_proportional_mrope_deltas(
                old_p3, prefix_len=prefix_len, target_span=target_span
            )
            old_deltas[li] = d_old
            max_old_t = max(max_old_t, m_t)

        rec_new_start = max_old_t + int(recent_gap)
        rec_dt = rec_new_start - rec_t0
        new_mp = int((rec_pos + rec_dt).max().item()) if nrec > 0 else max_old_t

        compact_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for j, li in enumerate(full_layers):
            K, V = kv_map[li]
            n_kv = K.shape[1]
            no = int(otok[j].shape[1])
            d_pref = torch.zeros(3, n_kv, prefix_len, dtype=torch.long, device=device)
            d_rec = torch.full((3, n_kv, nrec), rec_dt, dtype=torch.long, device=device)
            if no == 0:
                delta_3d = torch.cat([d_pref, d_rec], dim=2)
            else:
                delta_3d = torch.cat([d_pref, old_deltas[li], d_rec], dim=2)
            compact_kv[li] = (rot_keys_fn(K, delta_3d), V)
        return compact_kv, new_mp

    if mode == "monotonic":
        per_layer_deltas: Dict[int, Tuple[object, int]] = {}
        max_new_mp = int(prefix_len) + nrec
        empty_tok = torch.zeros(0, dtype=torch.long, device=device)
        for j, li in enumerate(full_layers):
            K = kv_map[li][0]
            n_kv = K.shape[1]
            no = int(otok[j].shape[1])
            if no == 0:
                d_h, mp_h = compute_monotonic_mrope_deltas(
                    pos3, prefix_len, empty_tok, rtok_dev, time_stride=time_stride
                )
                per_layer_deltas[li] = (d_h, mp_h)
                max_new_mp = max(max_new_mp, mp_h)
            else:
                d_list = []
                mp_heads = []
                for h in range(n_kv):
                    d_h, mp_h = compute_monotonic_mrope_deltas(
                        pos3, prefix_len, otok[j][h].to(device), rtok_dev, time_stride=time_stride
                    )
                    d_list.append(d_h)
                    mp_heads.append(mp_h)
                    max_new_mp = max(max_new_mp, mp_h)
                per_layer_deltas[li] = ((d_list, mp_heads), max(mp_heads))

        # Right-align every layer and KV head so recent windows end at the unified max_new_mp.
        compact_kv = {}
        for j, li in enumerate(full_layers):
            K, V = kv_map[li]
            no = int(otok[j].shape[1])
            if no == 0:
                d_h, mp_h = per_layer_deltas[li]
                d_aligned = d_h.clone()
                d_aligned[:, prefix_len:] += max_new_mp - mp_h
                compact_kv[li] = (rot_keys_fn(K, d_aligned), V)
            else:
                (d_list, mp_heads), _ = per_layer_deltas[li]
                d_aligned_list = []
                for d_h, mp_h in zip(d_list, mp_heads):
                    da = d_h.clone()
                    da[:, prefix_len:] += max_new_mp - mp_h
                    d_aligned_list.append(da)
                delta_3d_h = torch.stack(d_aligned_list, dim=1)
                compact_kv[li] = (rot_keys_fn(K, delta_3d_h), V)
        return compact_kv, max_new_mp

    raise ValueError(f"Unknown read compaction mode: {mode}")


def build_probe_kv(
    kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    full_layers: Sequence[int],
    prefix_keep: int = 32,
    recent_keep: int = 1024,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Build a short [prefix | recent] KV view skipping the old-memory store for fast query probing."""
    short_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    min_skip_len = int(recent_keep) + max(64, int(prefix_keep))
    for li in full_layers:
        K, V = kv_map[li]
        if K.shape[2] > min_skip_len:
            K_s = torch.cat([K[:, :, :prefix_keep, :], K[:, :, -recent_keep:, :]], dim=2)
            V_s = torch.cat([V[:, :, :prefix_keep, :], V[:, :, -recent_keep:, :]], dim=2)
            short_kv[li] = (K_s, V_s)
        else:
            short_kv[li] = (K, V)
    return short_kv


def compute_soft_focus_bias(
    q_probe: torch.Tensor,
    k_old: torch.Tensor,
    old_pos_t: torch.Tensor,
    n_blocks: int = 32,
    top_frac: float = 0.35,
    bot_frac: float = 0.30,
    top_boost: float = 1.2,
    bot_damp: float = -0.8,
) -> torch.Tensor:
    """Compute cross-head gentle Soft-Focus attention logit bias over retained old memory.

    All retained old-memory entries stay in the softmax (nothing is evicted or hard-masked).
    Temporal blocks are scored by top-25% query similarity per head, Z-score standardized
    within each KV head, and averaged across KV heads to form a shared temporal ranking.

    Args:
        q_probe: Question probe query tensor of shape (1, Hq, n_q, D).
        k_old: Retained old-memory keys of shape (1, Hk, n_old, D).
        old_pos_t: Temporal coordinates of retained old-memory entries, shape (Hk, n_old).
        n_blocks: Number of uniform temporal blocks along each head's retained timeline (default 32).
        top_frac: Fraction of valid blocks receiving ``top_boost`` (default 0.35).
        bot_frac: Fraction of valid blocks receiving ``bot_damp`` (default 0.30).
        top_boost: Positive logit bias for top-ranked blocks (default +1.2).
        bot_damp: Negative logit bias for bottom-ranked blocks (default -0.8).

    Returns:
        Float32 attention bias tensor of shape (Hk, n_old).
    """
    Hq = q_probe.shape[1]
    Hk, no = k_old.shape[1], k_old.shape[2]
    device = k_old.device
    if no == 0:
        return torch.zeros(Hk, 0, dtype=torch.float32, device=device)

    rep = Hq // Hk
    q_mean = q_probe[0].float().view(Hk, rep, -1, q_probe.shape[-1]).mean(dim=(1, 2))
    scale = float(q_probe.shape[-1]) ** -0.5
    sim = torch.einsum("hd,hnd->hn", q_mean, k_old[0].float()) * scale

    pos_f = old_pos_t.to(device).float()
    t_min = pos_f.min(dim=-1, keepdim=True).values
    t_max = pos_f.max(dim=-1, keepdim=True).values
    span = (t_max - t_min).clamp_min(1.0)
    bidx = (((pos_f - t_min) / span) * int(n_blocks)).long().clamp(0, int(n_blocks) - 1)

    block_scores = torch.full((Hk, n_blocks), -1e9, dtype=torch.float32, device=device)
    for b in range(n_blocks):
        mask_b = bidx == b
        if mask_b.any():
            for h in range(Hk):
                vals = sim[h][mask_b[h]]
                if vals.numel() > 0:
                    k_top = max(1, vals.numel() // 4)
                    block_scores[h, b] = vals.topk(k_top).values.mean()

    valid_b = (block_scores > -1e8).any(dim=0)
    if not valid_b.any():
        return torch.zeros(Hk, no, dtype=torch.float32, device=device)

    shared = torch.zeros(n_blocks, dtype=torch.float32, device=device)
    for h in range(Hk):
        vh = block_scores[h] > -1e8
        if int(vh.sum().item()) >= 2:
            vals = block_scores[h, vh]
            z = (vals - vals.mean()) / vals.std().clamp_min(1e-5)
            shared[vh] += z / float(Hk)

    valid_idx = valid_b.nonzero(as_tuple=False).squeeze(1)
    n_val = int(valid_idx.numel())
    if n_val <= 2:
        return torch.zeros(Hk, no, dtype=torch.float32, device=device)

    order = valid_idx[torch.argsort(shared[valid_idx], descending=True)]
    n_top = max(1, int(round(n_val * float(top_frac))))
    n_bot = max(1, int(round(n_val * float(bot_frac))))
    top_blocks = order[:n_top]
    bot_blocks = order[-n_bot:]

    b_bias = torch.zeros(n_blocks, dtype=torch.float32, device=device)
    b_bias[top_blocks] = float(top_boost)
    b_bias[bot_blocks] = float(bot_damp)
    return b_bias[bidx]


def compute_lse_reconstructed_scores(
    q: torch.Tensor,
    k_all: torch.Tensor,
    recent_start: int,
    n_prev: int,
    n_cur: int,
    causal_lse: Optional[torch.Tensor] = None,
    query_pos: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact Eq. (1) later-use attention scores via single-pass LSE reconstruction.

    Uses the exact mathematical identity for each sampled query ``r`` located at
    chunk-local position ``p = query_pos[r]`` (``0 <= p < n_cur``):
        LSE_unmasked(q_r) = logaddexp(LSE_causal(p), LSE_upper_tri(q_r, j > p))
    where LSE_upper_tri sums only strictly-future keys (``j > p``) inside the current
    chunk ``K_cur``. Only the ``n_prev`` recent-window keys and ``n_cur`` current-chunk
    keys are materialized, preserving exact ``n=128`` query subsampling semantics (for
    both ``n_cur <= 128`` and ``n_cur > 128``) and per-KV-head independent scoring.

    Args:
        q: Sampled current-chunk query tensor of shape (1, Hq, n_q, D).
        k_all: Full layer keys ``[prefix | old | recent_prev | current_chunk]``,
            shape (1, Hk, N_total, D).
        recent_start: Column offset of ``recent_prev`` inside ``k_all``.
        n_prev: Number of recent-window tokens to score.
        n_cur: Total number of tokens in the current chunk (tail of ``k_all``).
        causal_lse: Precomputed causal log-sum-exp over all ``n_cur`` chunk tokens
            of shape (Hk, rep, n_cur) or (1, Hq, n_cur) / (Hq, n_cur). If None,
            computes causal LSE directly at ``query_pos``.
        query_pos: Optional 1D long tensor of shape (n_q,) giving each query's
            real chunk-local position in ``[0, n_cur)``. Required when ``n_q != n_cur``;
            defaults to ``arange(n_cur)`` when omitted and ``n_q == n_cur``.

    Returns:
        Float32 attention mass tensor of shape (Hk, n_prev).
    """
    Hq, nq, head_dim = q.shape[1], q.shape[2], q.shape[3]
    Hk, n_tot = k_all.shape[1], k_all.shape[2]
    if n_prev <= 0 or nq <= 0:
        return torch.zeros(Hk, max(0, n_prev), dtype=torch.float32, device=q.device)

    if query_pos is None:
        if nq != n_cur:
            raise ValueError(f"query_pos is required when nq ({nq}) != n_cur ({n_cur})")
        q_idx = torch.arange(nq, device=q.device, dtype=torch.long)
    else:
        q_idx = query_pos.to(device=q.device, dtype=torch.long).reshape(-1)
        if q_idx.numel() != nq:
            raise ValueError(f"query_pos length ({q_idx.numel()}) != nq ({nq})")
        if int(q_idx.min().item()) < 0 or int(q_idx.max().item()) >= n_cur:
            raise ValueError(f"query_pos out of range [0, {n_cur})")

    rep = Hq // Hk
    scale = float(head_dim) ** -0.5
    qf = q[0].float().view(Hk, rep, nq, head_dim)
    k_rec = k_all[0, :, recent_start : recent_start + n_prev, :].float()
    k_cur = k_all[0, :, n_tot - n_cur :, :].float()

    if causal_lse is not None:
        lse_all = causal_lse.float().reshape(Hk, rep, n_cur)
        lse_causal = lse_all.index_select(-1, q_idx)
    else:
        k_full_f = k_all[0].float()
        logits_full = torch.einsum("hrqd,hkd->hrqk", qf, k_full_f) * scale
        nc_pref = n_tot - n_cur
        k_pos = torch.arange(n_tot, device=q.device)[None, :]
        upper_mask = k_pos > (nc_pref + q_idx[:, None])
        logits_causal = logits_full.masked_fill(upper_mask[None, None, :, :], float("-inf"))
        lse_causal = torch.logsumexp(logits_causal, dim=-1)

    logits_cur = torch.einsum("hrqd,hcd->hrqc", qf, k_cur) * scale
    j_idx = torch.arange(n_cur, device=q.device)[None, :]
    strictly_future = j_idx > q_idx[:, None]
    masked_logits = logits_cur.masked_fill(~strictly_future[None, None, :, :], float("-inf"))
    lse_upper = torch.logsumexp(masked_logits, dim=-1)
    lse_unmasked = torch.logaddexp(lse_causal, lse_upper)

    logits_rec = torch.einsum("hrqd,hnd->hrqn", qf, k_rec) * scale
    probs_rec = torch.exp(logits_rec - lse_unmasked.unsqueeze(-1))
    return probs_rec.sum(dim=(1, 2))


def run_native_efficient_attn_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    verify_state: Optional[Dict[str, object]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run fused CUDA memory-efficient attention returning both output and causal ln-LSE.

    Applies 8-element aligned additive causal bias when ``nc = nk - nq > 0`` and ``nq > 1``.
    Performs a one-time prefix-present numerical self-check on the first chunk with
    ``nc > 0 and nq > 1``; raises RuntimeError on unsupported runtime or verification failure.
    """
    if not query.is_cuda:
        raise RuntimeError("Native efficient attention LSE requires CUDA tensors")
    op = getattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", None)
    if op is None:
        raise RuntimeError("aten::_scaled_dot_product_efficient_attention is unavailable")

    batch, Hq, nq, head_dim = query.shape
    Hk, nk = key.shape[1], key.shape[2]
    nc = nk - nq
    rep = Hq // Hk
    k_rep = key.repeat_interleave(rep, dim=1) if rep > 1 else key
    v_rep = value.repeat_interleave(rep, dim=1) if rep > 1 else value

    if nq == 1:
        attn_bias = None
        is_causal = False
    elif nc == 0:
        attn_bias = None
        is_causal = True
    else:
        nk_pad = ((nk + 7) // 8) * 8
        m_pad = torch.zeros((batch, 1, nq, nk_pad), dtype=query.dtype, device=query.device)
        i_idx = torch.arange(nq, device=query.device)[:, None]
        j_idx = torch.arange(nk, device=query.device)[None, :]
        m_pad[:, :, :, :nk].masked_fill_((j_idx > nc + i_idx)[None, None, :, :], float("-inf"))
        attn_bias = m_pad[:, :, :, :nk].expand(batch, Hq, nq, nk)
        is_causal = False

    out, lse, _, _ = op(query, k_rep, v_rep, attn_bias, True, 0.0, is_causal, scale=float(scaling))
    lse_cut = lse[0, :, :nq].float().view(Hk, rep, nq).detach()

    if verify_state is not None and (not verify_state.get("verified_prefix")) and (nc > 0 and nq > 1):
        qf = query[0].float().view(Hk, rep, nq, head_dim)
        kf = key[0].float()
        lg_ref = torch.einsum("hrqd,hkd->hrqk", qf, kf) * float(scaling)
        i_idx = torch.arange(nq, device=query.device)[:, None]
        j_idx = torch.arange(nk, device=query.device)[None, :]
        lg_ref = lg_ref.masked_fill((j_idx > nc + i_idx)[None, None, :, :], float("-inf"))
        lse_ref = torch.logsumexp(lg_ref, dim=-1)
        diff_ln = float((lse_cut - lse_ref).abs().max().item())
        if (not math.isfinite(diff_ln)) or diff_ln >= 5e-2:
            verify_state["failed_reason"] = f"native_lse_verify_failed: max_diff={diff_ln:.6f}"
            raise RuntimeError(verify_state["failed_reason"])
        verify_state["verified_prefix"] = True
        verify_state["verify_max_diff"] = diff_ln

    return out.transpose(1, 2).contiguous(), lse_cut


class SinglePassLSEController:
    """Opt-in attention wrapper that captures causal LSE during streaming writes.

    When ``enabled`` is False (the default), calls pass straight through to the
    wrapped attention function with zero behavioral change. If native CUDA LSE
    is unavailable or fails its prefix self-check, the controller disables native
    capture and falls back transparently to the wrapped attention path.
    """

    def __init__(self, full_layers: Iterable[int]):
        self.full_layers = set(full_layers)
        self.enabled: bool = False
        self.active: bool = False
        self.native_disabled: bool = False
        self.lse: Dict[int, torch.Tensor] = {}
        self.verify_state: Dict[str, object] = {"verified_prefix": False}
        self.native_calls: int = 0
        self.fallback_calls: int = 0

    def reset_stats(self) -> None:
        self.native_disabled = False
        self.lse = {}
        self.verify_state = {"verified_prefix": False}
        self.native_calls = 0
        self.fallback_calls = 0

    def begin_chunk(self) -> None:
        self.lse = {}
        self.active = bool(self.enabled and not self.native_disabled)

    def end_chunk(self) -> None:
        self.active = False

    @contextmanager
    def context(self, enabled: bool):
        prev = self.enabled
        self.enabled = bool(enabled)
        if self.enabled:
            self.reset_stats()
        try:
            yield self
        finally:
            self.active = False
            self.lse = {}
            self.enabled = prev

    def wrap(self, prev_attn_fn: Callable):
        def _wrapped(module, query, key, value, attention_mask, **kw):
            li = getattr(module, "layer_idx", None)
            if self.active and li in self.full_layers:
                sc_ = kw.get("scaling", getattr(module, "scaling", query.shape[-1] ** -0.5))
                try:
                    attn_out, lse_c = run_native_efficient_attn_with_lse(
                        query, key, value, float(sc_), verify_state=self.verify_state
                    )
                    self.lse[li] = lse_c
                    self.native_calls += 1
                    return attn_out, None
                except RuntimeError:
                    self.native_disabled = True
                    self.active = False
                    self.lse.pop(li, None)
                    self.fallback_calls += 1
            return prev_attn_fn(module, query, key, value, attention_mask, **kw)

        return _wrapped
