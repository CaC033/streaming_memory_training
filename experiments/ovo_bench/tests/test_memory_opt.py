"""Pure-CPU unit tests for training-free Later-Use Memory optimizations.

Validates:
  1. Default-off equivalence & safe fallback when native CUDA LSE is unavailable,
     plus static compatibility with upstream inspect.getsource patch anchors.
  2. Read-side 3D MRoPE temporal compaction (proportional & monotonic s=2):
     identical 3-axis shift preserves within-frame 2D spatial relative rotations
     strictly (< 1e-5) while monotonically compacting sparse temporal spans.
  3. Read-side cross-head Soft-Focus bias: shape, value set {-0.8, 0.0, +1.2},
     shared cross-head block ranking, and zero dropped entries.
  4. Write-side single-pass LSE reconstruction:
     logaddexp(LSE_causal, LSE_upper_tri) matches full unmasked Eq. (1) scoring
     within < 1e-5 across GQA layouts and preserves per-KV-head indexing.
"""

import ast
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

OVO_DIR = Path(__file__).resolve().parents[1]
if str(OVO_DIR) not in sys.path:
    sys.path.insert(0, str(OVO_DIR))

from memory_opt import (  # noqa: E402
    SinglePassLSEController,
    build_compacted_kv_view,
    build_probe_kv,
    compute_lse_reconstructed_scores,
    compute_monotonic_mrope_deltas,
    compute_proportional_mrope_deltas,
    compute_soft_focus_bias,
    rotate_keys_3d,
)


def _rand_tensor(rng: np.random.Generator, shape, dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(rng.standard_normal(shape).astype(np.float32)).to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _mock_mrope_cos_sin(x: torch.Tensor, pos_3d: torch.Tensor):
    """Exact 3D MRoPE frequency layout splitting head_dim into (t, h, w) bands."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    # Partition half-dim into three axis sections (t, h, w)
    s_t = half // 3
    s_h = half // 3
    s_w = half - s_t - s_h
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float64, device=x.device) / float(half)))
    pos_f = pos_3d[:, 0, :].double()  # (3, N)
    freqs_t = pos_f[0][:, None] * inv_freq[:s_t][None, :]
    freqs_h = pos_f[1][:, None] * inv_freq[s_t : s_t + s_h][None, :]
    freqs_w = pos_f[2][:, None] * inv_freq[s_t + s_h :][None, :]
    freqs = torch.cat([freqs_t, freqs_h, freqs_w], dim=-1)  # (N, half)
    emb = torch.cat([freqs, freqs], dim=-1)[None, :, :]  # (1, N, D)
    return emb.cos().float(), emb.sin().float()


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    q_rot = (q * c) + (_rotate_half(q) * s)
    k_rot = (k * c) + (_rotate_half(k) * s)
    return q_rot, k_rot


def _reference_full_unmasked_eq1(
    q: torch.Tensor, k_all: torch.Tensor, recent_start: int, n_prev: int
) -> torch.Tensor:
    """Reference Paper Eq. (1): unmasked softmax over the entire KV cache."""
    Hk = k_all.shape[1]
    Hq = q.shape[1]
    rep = Hq // Hk
    k_rep = k_all.repeat_interleave(rep, dim=1)
    logits = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    probs = torch.softmax(logits, dim=-1)[0]
    rec_probs = probs[:, :, recent_start : recent_start + n_prev]
    return rec_probs.sum(dim=1).view(Hk, rep, n_prev).sum(dim=1)


def _make_synthetic_video_pos_3d(prefix_len: int, n_frames: int, h_grid: int, w_grid: int, frame_step: int):
    """Build realistic 3D MRoPE stream coordinates with large inter-frame timestamps."""
    pref = torch.arange(prefix_len, dtype=torch.long)[None, :].expand(3, -1)
    t_list, h_list, w_list = [], [], []
    for f in range(n_frames):
        t_val = prefix_len + f * frame_step
        for r in range(h_grid):
            for c in range(w_grid):
                t_list.append(t_val)
                h_list.append(t_val + r)
                w_list.append(t_val + c)
    vis = torch.tensor([t_list, h_list, w_list], dtype=torch.long)
    return torch.cat([pref, vis], dim=1)


def test_default_off_compaction_and_lse_controller_equivalence():
    """Default-off switches must act as strict identity passthroughs."""
    rng = np.random.default_rng(101)
    prefix_len = 8
    full_layers = [3, 7, 11, 15]
    kv_map = {
        li: (_rand_tensor(rng, (1, 2, 24, 24)), _rand_tensor(rng, (1, 2, 24, 24)))
        for li in full_layers
    }
    pos_3d = _make_synthetic_video_pos_3d(prefix_len, n_frames=8, h_grid=2, w_grid=2, frame_step=1000)
    otok = [
        torch.tensor([[8, 9, 16, 17, 24, 25, 32, 33], [8, 10, 16, 18, 24, 26, 32, 34]], dtype=torch.long)
        if li in (3, 7)
        else torch.zeros(2, 0, dtype=torch.long)
        for li in full_layers
    ]
    rtok = torch.arange(32, 40, dtype=torch.long)

    def _forbid_rot(*_args, **_kwargs):
        raise AssertionError("rot_keys_fn must not be called when mode='none'")

    out_kv, out_mp = build_compacted_kv_view(
        kv_map, full_layers, pos_3d, prefix_len, otok, rtok, _forbid_rot, mode="none", orig_mp=9999
    )
    assert out_mp == 9999
    for li in full_layers:
        assert out_kv[li][0] is kv_map[li][0]
        assert out_kv[li][1] is kv_map[li][1]

    # SinglePassLSEController default-off passthrough and CPU safe fallback
    ctrl = SinglePassLSEController(full_layers)
    calls = []

    def _prev_attn(module, query, key, value, attention_mask, **kw):
        calls.append(module.layer_idx)
        return query.transpose(1, 2).contiguous(), None

    wrapped = ctrl.wrap(_prev_attn)

    class _DummyMod:
        layer_idx = 3
        scaling = 24**-0.5

    q = _rand_tensor(rng, (1, 4, 5, 24))
    k = _rand_tensor(rng, (1, 2, 12, 24))
    v = _rand_tensor(rng, (1, 2, 12, 24))

    # Default off -> direct passthrough
    out_off, _ = wrapped(_DummyMod(), q, k, v, None)
    assert calls == [3]
    assert torch.equal(out_off, q.transpose(1, 2).contiguous())
    assert ctrl.native_calls == 0 and ctrl.fallback_calls == 0

    # Opt-in on CPU -> safely disables native CUDA path and falls back to _prev_attn
    with ctrl.context(True):
        ctrl.begin_chunk()
        out_fb, _ = wrapped(_DummyMod(), q, k, v, None)
        ctrl.end_chunk()
        assert torch.equal(out_fb, q.transpose(1, 2).contiguous())
        assert ctrl.native_disabled is True
        assert ctrl.fallback_calls == 1
        assert 3 not in ctrl.lse
    assert ctrl.enabled is False


def test_upstream_source_patch_anchors_preserved():
    """Ensure m100lib.py and m150.py parse cleanly and keep getsource anchors & CLI defaults intact."""
    m100_src = (OVO_DIR / "m100lib.py").read_text(encoding="utf-8")
    m150_src = (OVO_DIR / "m150.py").read_text(encoding="utf-8")
    ast.parse(m100_src)
    m150_tree = ast.parse(m150_src)
    assert "def stream100(" in m100_src
    assert "cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)" in m100_src
    assert "assert tot <= btot, ('budget', k, tot, btot)" in m100_src
    assert "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]" in m100_src
    # Verify both m100lib.py and m150.py preserve n=128 subsampling, query_pos, and nprev==0 RNG parity
    assert "queries_with_idx(H, li, S['pos'][:, :, a:b], n=128)" in m100_src
    assert "query_pos=qsel" in m100_src
    assert "torch.randperm(L, device=DEV)" in m100_src
    assert "m100lib.queries_with_idx(H, li, S['pos'][:, :, a:b], n=128)" in m150_src
    assert "query_pos=qsel" in m150_src
    assert "torch.randperm(L, device=DEV)" in m150_src

    # Verify default-off CLI flag values in m150.py without importing model checkpoints
    defaults = {}
    for node in ast.walk(m150_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                flag = node.args[0].value
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        defaults[flag] = kw.value.value
    assert defaults.get("--read-compaction") == "none"
    assert defaults.get("--compaction-stride") == 2
    assert defaults.get("--compaction-span") == 12288
    assert defaults.get("--soft-focus") is False
    assert defaults.get("--singlepass-lse") is False


def test_multichunk_streaming_lse_vs_full_rescan_eviction_and_rng_parity():
    """Mirror m100lib/m150 call boundary across nprev==0, L<=128, L>128, multi-layer FACL, and RNG state."""
    rng = np.random.default_rng(505)
    Hk, rep, head_dim = 2, 4, 24
    Hq = Hk * rep
    P, wn, cap_old = 12, 32, 24
    facl = [2, 2, 0]
    n_layers = len(facl)
    # Include chunk 0 (nprev==0), normal chunk (L<=128), and oversized chunk (L=160 > 128)
    chunk_lens = [16, 20, 160, 24, 140]

    k_pref = [_rand_tensor(rng, (1, Hk, P, head_dim)) for _ in range(n_layers)]
    v_pref = [_rand_tensor(rng, (1, Hk, P, head_dim)) for _ in range(n_layers)]
    # Pre-generate deterministic per-chunk per-layer (k, v, full_q) tensors
    chunks_data = []
    for L in chunk_lens:
        per_l = []
        for _ in range(n_layers):
            per_l.append(
                (
                    _rand_tensor(rng, (1, Hk, L, head_dim)),
                    _rand_tensor(rng, (1, Hk, L, head_dim)),
                    _rand_tensor(rng, (1, Hq, L, head_dim)),
                )
            )
        chunks_data.append(per_l)

    init_rng_state = torch.get_rng_state()

    def _run_sim(use_lse: bool):
        torch.set_rng_state(init_rng_state.clone())
        K = [x.clone() for x in k_pref]
        V = [x.clone() for x in v_pref]
        otok = [torch.zeros(Hk, 0, dtype=torch.long) for _ in range(n_layers)]
        oscr = [torch.zeros(Hk, 0, dtype=torch.float32) for _ in range(n_layers)]
        ruse = [torch.zeros(Hk, 0, dtype=torch.float32) for _ in range(n_layers)]
        rtok = torch.zeros(0, dtype=torch.long)
        rchk = torch.zeros(0, dtype=torch.long)
        cursor = P
        scale = head_dim**-0.5

        for c_idx, L in enumerate(chunk_lens):
            nprev = len(rtok)
            rtok = torch.cat([rtok, torch.arange(cursor, cursor + L, dtype=torch.long)])
            rchk = torch.cat([rchk, torch.full((L,), c_idx, dtype=torch.long)])
            mrec = torch.cat([torch.ones(nprev, dtype=torch.bool), torch.zeros(L, dtype=torch.bool)])
            cursor += L

            for j in range(n_layers):
                k_c, v_c, q_full = chunks_data[c_idx][j]
                K[j] = torch.cat([K[j], k_c], dim=2)
                V[j] = torch.cat([V[j], v_c], dim=2)
                ruse[j] = torch.cat([ruse[j], torch.zeros(Hk, L, dtype=torch.float32)], dim=1)
                if facl[j] == 0:
                    continue

                if use_lse:
                    # Simulate full-chunk causal LSE returned by single-pass forward
                    n_tot = K[j].shape[2]
                    qf_all = q_full[0].float().view(Hk, rep, L, head_dim)
                    lg_full = torch.einsum("hrqd,hkd->hrqk", qf_all, K[j][0].float()) * scale
                    nc_pref = n_tot - L
                    q_pos_all = torch.arange(L)[:, None]
                    k_pos_all = torch.arange(n_tot)[None, :]
                    lse_c = torch.logsumexp(
                        lg_full.masked_fill((k_pos_all > (nc_pref + q_pos_all))[None, None, :, :], float("-inf")),
                        dim=-1,
                    )
                    if nprev:
                        qsel = torch.randperm(L)[:128]
                        qv = q_full[:, :, qsel, :]
                        o = P + otok[j].shape[1]
                        ruse[j][:, mrec] += compute_lse_reconstructed_scores(
                            qv, K[j], o, nprev, L, causal_lse=lse_c, query_pos=qsel
                        )
                    else:
                        torch.randperm(L)
                else:
                    # Exact upstream m100lib/m150 boundary: always draws randperm(L)[:128]
                    qsel = torch.randperm(L)[:128]
                    qv = q_full[:, :, qsel, :]
                    if nprev:
                        o = P + otok[j].shape[1]
                        ruse[j][:, mrec] += _reference_full_unmasked_eq1(qv, K[j], o, nprev)

            nf = 0
            while True:
                rc = rchk[nf:]
                uniq_c = torch.unique(rc)
                if len(rc) <= wn or len(uniq_c) <= 1:
                    break
                kk = int(uniq_c.min().item())
                nf += int((rc == kk).sum().item())

            if nf > 0:
                lv = rtok[:nf]
                nrec = len(rtok) - nf
                for j in range(n_layers):
                    no = otok[j].shape[1]
                    r0 = P + no
                    ctok = torch.cat([otok[j], lv[None].expand(Hk, -1)], dim=1)
                    ccol = torch.cat(
                        [P + torch.arange(no)[None].expand(Hk, -1), (r0 + torch.arange(nf))[None].expand(Hk, -1)],
                        dim=1,
                    )
                    cscr = torch.cat([oscr[j], ruse[j][:, :nf]], dim=1)
                    capj = 0 if facl[j] == 0 else cap_old
                    nc_ = ctok.shape[1]
                    if nc_ > capj:
                        ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(Hk, 0, dtype=torch.long)
                    else:
                        ki = torch.arange(nc_)[None].expand(Hk, -1)
                    ki = ki.gather(1, ctok.gather(1, ki).argsort(dim=1))
                    cols = torch.cat(
                        [
                            torch.arange(P)[None].expand(Hk, -1),
                            ccol.gather(1, ki),
                            (r0 + nf + torch.arange(nrec))[None].expand(Hk, -1),
                        ],
                        dim=1,
                    )
                    ix = cols[None, :, :, None]
                    K[j] = torch.gather(K[j], 2, ix.expand(-1, -1, -1, head_dim))
                    V[j] = torch.gather(V[j], 2, ix.expand(-1, -1, -1, head_dim))
                    otok[j] = ctok.gather(1, ki)
                    oscr[j] = cscr.gather(1, ki)
                    ruse[j] = ruse[j][:, nf:]
                rtok = rtok[nf:]
                rchk = rchk[nf:]

        trailing_draw = torch.rand(Hk, 16)
        final_rng_state = torch.get_rng_state()
        return K, V, otok, oscr, trailing_draw, final_rng_state

    K_ref, V_ref, otok_ref, oscr_ref, draw_ref, rng_ref = _run_sim(use_lse=False)
    K_lse, V_lse, otok_lse, oscr_lse, draw_lse, rng_lse = _run_sim(use_lse=True)

    # Bitwise identical RNG state & subsequent random draws
    assert torch.equal(rng_lse, rng_ref)
    assert torch.equal(draw_lse, draw_ref)
    for j in range(n_layers):
        assert torch.equal(otok_lse[j], otok_ref[j])
        assert torch.equal(K_lse[j], K_ref[j])
        assert torch.equal(V_lse[j], V_ref[j])
        if oscr_ref[j].numel() > 0:
            assert float((oscr_lse[j] - oscr_ref[j]).abs().max().item()) < 1e-5


@pytest.mark.parametrize("mode", ["proportional", "monotonic"])
def test_mrope_3d_compaction_preserves_intra_frame_spatial_geometry(mode: str):
    """Equal 3-axis shifts must preserve within-frame (h-t, w-t) geometry & pairwise inner products."""
    rng = np.random.default_rng(202)
    prefix_len = 6
    h_grid, w_grid = 3, 3
    per_frame = h_grid * w_grid
    # Sparse long-video timestamps spanning > 200,000 positions
    pos_3d = _make_synthetic_video_pos_3d(prefix_len, n_frames=24, h_grid=h_grid, w_grid=w_grid, frame_step=10000)

    # Keep frames 0, 5, 14, 20 in old memory (different subsets per head), frames 22-23 in recent window
    f0 = torch.arange(prefix_len + 0 * per_frame, prefix_len + 1 * per_frame)
    f5 = torch.arange(prefix_len + 5 * per_frame, prefix_len + 6 * per_frame)
    f14 = torch.arange(prefix_len + 14 * per_frame, prefix_len + 15 * per_frame)
    f20 = torch.arange(prefix_len + 20 * per_frame, prefix_len + 21 * per_frame)
    h0_store = torch.cat([f0, f5, f14])
    h1_store = torch.cat([f0, f14, f20])
    otok_store = torch.stack([h0_store, h1_store], dim=0)  # (2, 27)
    rtok = torch.arange(prefix_len + 22 * per_frame, prefix_len + 24 * per_frame)

    full_layers = [3, 15]
    head_dim = 24
    # Build post-RoPE keys from raw keys at original sparse 3D positions
    n_store_tot = prefix_len + otok_store.shape[1] + rtok.numel()
    n_late_tot = prefix_len + rtok.numel()

    k_raw_early = _rand_tensor(rng, (1, 2, n_store_tot, head_dim))
    k_raw_late = _rand_tensor(rng, (1, 2, n_late_tot, head_dim))
    v_early = _rand_tensor(rng, (1, 2, n_store_tot, head_dim))
    v_late = _rand_tensor(rng, (1, 2, n_late_tot, head_dim))

    # Apply initial 3D MRoPE per head at original positions
    pref_idx = torch.arange(prefix_len, dtype=torch.long)
    orig_pos_early_heads = torch.stack(
        [pos_3d[:, torch.cat([pref_idx, otok_store[h], rtok])] for h in range(2)], dim=1
    )  # (3, 2, N)
    orig_pos_late = pos_3d[:, torch.cat([pref_idx, rtok])]  # (3, N_late)

    k_early = rotate_keys_3d(k_raw_early, orig_pos_early_heads, _mock_mrope_cos_sin, _apply_rope)
    k_late = rotate_keys_3d(k_raw_late, orig_pos_late, _mock_mrope_cos_sin, _apply_rope)

    kv_map = {3: (k_early, v_early), 15: (k_late, v_late)}
    otok_list = [otok_store, torch.zeros(2, 0, dtype=torch.long)]

    def _rot_fn(K, d3):
        return rotate_keys_3d(K, d3, _mock_mrope_cos_sin, _apply_rope)

    compact_kv, new_mp = build_compacted_kv_view(
        kv_map,
        full_layers,
        pos_3d,
        prefix_len,
        otok_list,
        rtok,
        _rot_fn,
        mode=mode,
        time_stride=2,
        target_span=1024,
    )

    # Original tensors must remain unmutated
    assert compact_kv[3][1] is v_early
    assert new_mp < int(pos_3d.max().item())

    # Verify delta invariants directly on helper outputs
    if mode == "proportional":
        old_p3 = pos_3d[:, otok_store]
        d_old, max_t = compute_proportional_mrope_deltas(old_p3, prefix_len=prefix_len, target_span=1024)
        assert torch.equal(d_old[0], d_old[1]) and torch.equal(d_old[0], d_old[2])
        new_p3 = old_p3 + d_old
        assert torch.equal(new_p3[1] - new_p3[0], old_p3[1] - old_p3[0])
        assert torch.equal(new_p3[2] - new_p3[0], old_p3[2] - old_p3[0])
        assert bool((new_p3[0, :, 1:] >= new_p3[0, :, :-1]).all())
        assert max_t <= prefix_len + 1024
        # Incremental rotation of post-RoPE keys must match direct RoPE at new positions (< 1e-5)
        k_old_post = k_early[:, :, prefix_len : prefix_len + otok_store.shape[1], :]
        k_old_raw = k_raw_early[:, :, prefix_len : prefix_len + otok_store.shape[1], :]
        k_inc = rotate_keys_3d(k_old_post, d_old, _mock_mrope_cos_sin, _apply_rope)
        k_dir = rotate_keys_3d(k_old_raw, new_p3, _mock_mrope_cos_sin, _apply_rope)
        assert float((k_inc - k_dir).abs().max().item()) < 1e-5
    else:
        for h in range(2):
            d_h, _ = compute_monotonic_mrope_deltas(pos_3d, prefix_len, otok_store[h], rtok, time_stride=2)
            assert torch.equal(d_h[:, :prefix_len], torch.zeros(3, prefix_len, dtype=torch.long))
            assert torch.equal(d_h[0], d_h[1]) and torch.equal(d_h[0], d_h[2])
            old_h = orig_pos_early_heads[:, h, :]
            new_h = old_h + d_h
            assert torch.equal(new_h[1] - new_h[0], old_h[1] - old_h[0])
            assert torch.equal(new_h[2] - new_h[0], old_h[2] - old_h[0])
            assert bool((new_h[0, prefix_len + 1 :] >= new_h[0, prefix_len:-1]).all())
            # Large inter-frame gaps (>4) must be capped to stride=2
            uniq_new = torch.unique(new_h[0, prefix_len:], sorted=True)
            assert int((uniq_new[1:] - uniq_new[:-1]).max().item()) <= 2
            # Incremental rotation matches direct RoPE at new positions (< 1e-5)
            k_inc_h = rotate_keys_3d(k_early[:, h : h + 1], d_h, _mock_mrope_cos_sin, _apply_rope)
            k_dir_h = rotate_keys_3d(k_raw_early[:, h : h + 1], new_h, _mock_mrope_cos_sin, _apply_rope)
            assert float((k_inc_h - k_dir_h).abs().max().item()) < 1e-5

    # Critical geometric invariant: for all pairs of patches inside frame 0 (positions prefix_len .. prefix_len+8),
    # pairwise key dot products are strictly invariant under equal 3-axis translation!
    k_orig_f0 = k_early[0, :, prefix_len : prefix_len + per_frame, :]
    k_comp_f0 = compact_kv[3][0][0, :, prefix_len : prefix_len + per_frame, :]
    gram_orig = torch.matmul(k_orig_f0, k_orig_f0.transpose(-1, -2))
    gram_comp = torch.matmul(k_comp_f0, k_comp_f0.transpose(-1, -2))
    max_gram_err = float((gram_orig - gram_comp).abs().max().item())
    assert max_gram_err < 1e-5, f"Intra-frame spatial geometry perturbed: max_gram_err={max_gram_err}"


def test_soft_focus_bias_shape_values_and_cross_head_ranking():
    """Soft-Focus must keep all entries, output {-0.8, 0.0, +1.2}, and rank aligned blocks highest."""
    rng = np.random.default_rng(303)
    Hk, rep, n_q, head_dim = 2, 4, 6, 32
    Hq = Hk * rep
    n_blocks = 32
    per_block = 8
    n_old = n_blocks * per_block

    # Deterministic unit-ish query along basis direction per head
    q_dir = _rand_tensor(rng, (Hk, head_dim))
    q_dir = q_dir / q_dir.norm(dim=-1, keepdim=True)
    q_probe = q_dir[:, None, None, :].expand(Hk, rep, n_q, head_dim).reshape(1, Hq, n_q, head_dim).clone()

    k_old = _rand_tensor(rng, (1, Hk, n_old, head_dim)) * 0.1
    # Strongly align blocks 2..5 across BOTH heads, strongly anti-align blocks 26..29
    for b in range(2, 6):
        s0, s1 = b * per_block, (b + 1) * per_block
        k_old[0, :, s0:s1, :] = q_dir[:, None, :] * 4.0
    for b in range(26, 30):
        s0, s1 = b * per_block, (b + 1) * per_block
        k_old[0, :, s0:s1, :] = -q_dir[:, None, :] * 4.0

    old_pos_t = torch.arange(n_old, dtype=torch.long)[None, :].expand(Hk, -1)
    bias = compute_soft_focus_bias(
        q_probe, k_old, old_pos_t, n_blocks=32, top_frac=0.35, bot_frac=0.30, top_boost=1.2, bot_damp=-0.8
    )

    assert bias.shape == (Hk, n_old)
    assert bias.dtype == torch.float32
    assert torch.isfinite(bias).all()

    uniq_vals = sorted({round(float(x), 4) for x in bias.reshape(-1).tolist()})
    assert uniq_vals == [-0.8, 0.0, 1.2]

    # Top 35% of 32 = 11 blocks, bottom 30% of 32 = 10 blocks (shared across both heads)
    assert torch.equal(bias[0], bias[1])
    assert int((bias[0] == 1.2).sum().item()) == round(32 * 0.35) * per_block
    assert int((bias[0] == -0.8).sum().item()) == round(32 * 0.30) * per_block

    # Aligned blocks must get +1.2; anti-aligned blocks must get -0.8
    assert bool((bias[:, 2 * per_block : 6 * per_block] == 1.2).all())
    assert bool((bias[:, 26 * per_block : 30 * per_block] == -0.8).all())

    # Empty old-memory edge case & probe KV builder
    empty_bias = compute_soft_focus_bias(q_probe, k_old[:, :, :0, :], old_pos_t[:, :0])
    assert empty_bias.shape == (Hk, 0)

    kv_big = {3: (_rand_tensor(rng, (1, Hk, 2500, head_dim)), _rand_tensor(rng, (1, Hk, 2500, head_dim)))}
    probe_kv = build_probe_kv(kv_big, [3], prefix_keep=32, recent_keep=1024)
    assert probe_kv[3][0].shape[2] == 32 + 1024


@pytest.mark.parametrize("hk,rep,n_pref,n_old,n_prev,n_cur", [(2, 4, 16, 128, 64, 24), (4, 4, 10, 64, 48, 32)])
def test_singlepass_lse_reconstruction_matches_full_unmasked_eq1(
    hk: int, rep: int, n_pref: int, n_old: int, n_prev: int, n_cur: int
):
    """logaddexp(LSE_causal, LSE_upper_tri) must match full unmasked Eq. (1) within < 1e-5."""
    rng = np.random.default_rng(404 + hk * 10 + n_cur)
    hq = hk * rep
    head_dim = 32
    n_tot = n_pref + n_old + n_prev + n_cur
    recent_start = n_pref + n_old

    q = _rand_tensor(rng, (1, hq, n_cur, head_dim))
    k_all = _rand_tensor(rng, (1, hk, n_tot, head_dim))

    ref_scores = _reference_full_unmasked_eq1(q, k_all, recent_start=recent_start, n_prev=n_prev)

    # Compute exact causal LSE independently (simulating native fused attention forward return)
    scale = head_dim**-0.5
    qf = q[0].float().view(hk, rep, n_cur, head_dim)
    logits_full = torch.einsum("hrqd,hkd->hrqk", qf, k_all[0].float()) * scale
    nc_pref = n_tot - n_cur
    q_pos = torch.arange(n_cur)[:, None]
    k_pos = torch.arange(n_tot)[None, :]
    logits_causal = logits_full.masked_fill((k_pos > (nc_pref + q_pos))[None, None, :, :], float("-inf"))
    lse_causal = torch.logsumexp(logits_causal, dim=-1)

    recon_scores = compute_lse_reconstructed_scores(
        q, k_all, recent_start=recent_start, n_prev=n_prev, n_cur=n_cur, causal_lse=lse_causal
    )
    recon_scores_internal = compute_lse_reconstructed_scores(
        q, k_all, recent_start=recent_start, n_prev=n_prev, n_cur=n_cur, causal_lse=None
    )

    assert recon_scores.shape == (hk, n_prev)
    max_err = float((recon_scores - ref_scores).abs().max().item())
    max_err_internal = float((recon_scores_internal - ref_scores).abs().max().item())
    assert max_err < 1e-5, f"LSE reconstruction mismatch vs full unmasked Eq.(1): max_err={max_err}"
    assert max_err_internal < 1e-5

    # Contrast: omitting upper-triangular correction creates non-trivial error
    k_rec = k_all[0, :, recent_start : recent_start + n_prev, :].float()
    logits_rec = torch.einsum("hrqd,hnd->hrqn", qf, k_rec) * scale
    causal_only_scores = torch.exp(logits_rec - lse_causal.unsqueeze(-1)).sum(dim=(1, 2))
    causal_only_err = float((causal_only_scores - ref_scores).abs().max().item())
    assert causal_only_err > 1e-2, f"Expected causal-only bias > 1e-2, got {causal_only_err}"


@pytest.mark.parametrize("hk,rep,n_pref,n_old,n_prev,n_cur,n_sample", [(2, 4, 20, 96, 64, 160, 128), (4, 4, 16, 64, 48, 96, 128)])
def test_singlepass_lse_sampled_queries_with_oversized_chunks_and_per_head_scoring(
    hk: int, rep: int, n_pref: int, n_old: int, n_prev: int, n_cur: int, n_sample: int
):
    """Exact equivalence (<1e-5) for n=128 sampled queries (including L > 128), prefix, and per-head scoring."""
    rng = np.random.default_rng(606 + hk * 10 + n_cur)
    hq = hk * rep
    head_dim = 32
    n_tot = n_pref + n_old + n_prev + n_cur
    recent_start = n_pref + n_old

    q_full = _rand_tensor(rng, (1, hq, n_cur, head_dim))
    k_all = _rand_tensor(rng, (1, hk, n_tot, head_dim))
    # Give head 0 and head 1 distinct magnitudes to verify per-head independent scoring
    k_all[:, 0, :, :] *= 1.5
    k_all[:, 1, :, :] *= 0.6

    # Compute full-chunk causal LSE over all n_cur positions (as returned by single-pass forward)
    scale = head_dim**-0.5
    qf_all = q_full[0].float().view(hk, rep, n_cur, head_dim)
    logits_full = torch.einsum("hrqd,hkd->hrqk", qf_all, k_all[0].float()) * scale
    nc_pref = n_tot - n_cur
    q_pos_all = torch.arange(n_cur)[:, None]
    k_pos_all = torch.arange(n_tot)[None, :]
    lse_causal_full = torch.logsumexp(
        logits_full.masked_fill((k_pos_all > (nc_pref + q_pos_all))[None, None, :, :], float("-inf")), dim=-1
    )

    # Sample up to n_sample=128 queries in permuted order (exact memc3.queries boundary)
    perm_np = rng.permutation(n_cur)[:n_sample]
    sel = torch.from_numpy(perm_np.astype(np.int64))
    q_sel = q_full[:, :, sel, :]

    ref_scores = _reference_full_unmasked_eq1(q_sel, k_all, recent_start=recent_start, n_prev=n_prev)
    recon_scores = compute_lse_reconstructed_scores(
        q_sel, k_all, recent_start=recent_start, n_prev=n_prev, n_cur=n_cur, causal_lse=lse_causal_full, query_pos=sel
    )
    recon_internal = compute_lse_reconstructed_scores(
        q_sel, k_all, recent_start=recent_start, n_prev=n_prev, n_cur=n_cur, causal_lse=None, query_pos=sel
    )

    assert recon_scores.shape == (hk, n_prev)
    max_err = float((recon_scores - ref_scores).abs().max().item())
    max_err_int = float((recon_internal - ref_scores).abs().max().item())
    assert max_err < 1e-5, f"Sampled LSE reconstruction mismatch (n_cur={n_cur}, n_q={len(sel)}): max_err={max_err}"
    assert max_err_int < 1e-5
    # Verify per-head scores are genuinely distinct across heads
    assert float((recon_scores[0] - recon_scores[1]).abs().max().item()) > 1e-2

    # Contrast: naive sequential positions 0..len(sel)-1 on permuted queries breaks upper-tri alignment
    wrong_pos = torch.arange(len(sel), dtype=torch.long)
    wrong_scores = compute_lse_reconstructed_scores(
        q_sel,
        k_all,
        recent_start=recent_start,
        n_prev=n_prev,
        n_cur=n_cur,
        causal_lse=lse_causal_full,
        query_pos=wrong_pos,
    )
    assert float((wrong_scores - ref_scores).abs().max().item()) > 1e-2

    # Error guard: omitting query_pos when nq != n_cur must raise ValueError
    if len(sel) != n_cur:
        with pytest.raises(ValueError, match="query_pos is required"):
            compute_lse_reconstructed_scores(
                q_sel, k_all, recent_start=recent_start, n_prev=n_prev, n_cur=n_cur, causal_lse=lse_causal_full
            )
