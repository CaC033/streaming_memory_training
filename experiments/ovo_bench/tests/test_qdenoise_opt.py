"""Pure-CPU unit tests for read-side Q-Denoise and causal CR Gate."""

import ast
import math
from pathlib import Path
import sys

import torch

_OVO_DIR = Path(__file__).resolve().parents[1]
if str(_OVO_DIR) not in sys.path:
    sys.path.insert(0, str(_OVO_DIR))

from qdenoise_opt import (
    QDenoiseConfig,
    QDenoiseProbeController,
    QDenoiseProbeStop,
    build_bayes_logprior_bias,
    build_chunk_relevance_timeline,
    build_paramfree_chunk_timeline,
    build_qdenoise_kv_view,
    build_qdenoise_soft_bias,
    build_tok2chunk_table,
    compute_content_len,
    compute_continuous_cr_scale,
    compute_probe_token_stats,
    compute_stream_compression_ratio,
    orthogonal_denoise_attention,
    parse_explicit_timestamps,
    read_with_qdenoise,
    select_judge_layer_weights,
    select_mid_depth_judge_layers,
    should_trigger_qdenoise,
)


class _DummyLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor):
        self.keys = keys
        self.values = values
        self.recurrent_states = torch.zeros(1, 2, 4, 4)
        self.conv_states = torch.zeros(1, 4, 3)


class _DummyCache:
    def __init__(self, full_layers, kv_map):
        max_li = max(full_layers) + 1
        self.layers = [None] * max_li
        for i in range(max_li):
            if i in kv_map:
                self.layers[i] = _DummyLayer(*kv_map[i])
            else:
                self.layers[i] = _DummyLayer(torch.empty(0), torch.empty(0))


class _DummyAttnModule:
    def __init__(self, layer_idx: int, scaling: float):
        self.layer_idx = layer_idx
        self.scaling = scaling


def _dummy_sdpa(module, query, key, value, attn_mask, dropout=0.0, scaling=None, is_causal=False):
    _, Hq, nq, D = query.shape
    Hk = key.shape[1]
    rep = Hq // Hk
    sc = scaling if scaling is not None else D**-0.5
    k_rep = key.repeat_interleave(rep, dim=1)
    v_rep = value.repeat_interleave(rep, dim=1)
    logits = torch.matmul(query.float(), k_rep.float().transpose(-1, -2)) * float(sc)
    if attn_mask is not None:
        logits = logits + attn_mask.float()
    probs = torch.softmax(logits, dim=-1)
    out = torch.matmul(probs, v_rep.float()).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def test_default_off_strict_identity():
    cfg = QDenoiseConfig()
    assert cfg.enabled is False
    ctrl = QDenoiseProbeController()
    assert ctrl.active is False

    calls = {"lm": 0, "base": 0}

    def fake_lm(**kwargs):
        calls["lm"] += 1
        raise AssertionError("LM probe must not be called when disabled")

    def fake_base_read(cache, mp, sid):
        calls["base"] += 1
        return [1.0, 2.0, 3.0, 4.0]

    out = read_with_qdenoise(
        cfg=cfg,
        controller=ctrl,
        lm=fake_lm,
        emb=lambda x: x,
        cache="sentinel_cache",
        mp=100,
        sid=torch.tensor([1, 2, 3, 4]),
        content_len=2,
        full_layers=[3, 7, 11],
        lay=[{"P": 14, "old": 4096, "rec": 1024}] * 3,
        otok=[],
        oscr=[],
        tok2chunk=torch.zeros(10, dtype=torch.long),
        nC=10,
        total_streamed_tokens=100000,
        kv_of_fn=lambda c: {},
        set_kv_fn=lambda c, kv: None,
        lin_states_fn=lambda c: {},
        set_lin_fn=lambda c, st: None,
        base_read_fn=fake_base_read,
    )
    assert out == [1.0, 2.0, 3.0, 4.0]
    assert calls["lm"] == 0
    assert calls["base"] == 1
    assert ctrl.active is False


def test_differential_visual_sink_cancellation():
    torch.manual_seed(42)
    P, no, nrec, nq, Hq, Hk, D = 14, 256, 32, 20, 8, 2, 64
    nk = P + no + nrec + nq
    q = torch.randn(1, Hq, nq, D) * 0.1
    k = torch.randn(1, Hk, nk, D) * 0.1

    # Strong visual sink at old token 5 aligned with ALL queries (including template)
    k[0, :, P + 5, :] = 3.0
    q[0, :, :, :] += 1.0
    # True query-relevant token at old token 100 aligned ONLY with content token 3
    k[0, :, P + 100, :] = 0.0
    k[0, :, P + 100, 0:8] = 5.0
    q[0, :, 3, 0:8] = 5.0

    st = compute_probe_token_stats(
        q, k, scaling=D**-0.5, prefix_len=P, n_old=no, content_len=12, topk_q=2
    )
    assert st["p_cnt_topk"].shape == (Hk, no)
    assert st["p_cnt_mean"].shape == (Hk, no)
    assert st["p_last"].shape == (Hk, no)
    assert st["p_tmpl"].shape == (Hk, no)

    # Without differential cancellation, sink at 5 has large template attention mass
    assert float(st["p_tmpl"][:, 5].mean()) > float(st["p_tmpl"][:, 100].mean()) * 10.0

    # With differential cancellation, target token 100 strictly beats sink token 5
    diff_score = (0.65 * st["p_cnt_topk"] + 0.35 * st["p_last"] - 1.0 * st["p_tmpl"]).clamp_min(0.0)
    assert float(diff_score[:, 100].mean()) > float(diff_score[:, 5].mean())

    # Verify exact match against manual formula
    rep = Hq // Hk
    nc = nk - nq
    logits_ref = torch.matmul(q.float(), k.repeat_interleave(rep, dim=1).float().transpose(-1, -2)) * (D**-0.5)
    causal = torch.triu(torch.ones(nq, nq, dtype=torch.bool), diagonal=1)
    logits_ref[:, :, :, nc:].masked_fill_(causal[None, None], float("-inf"))
    p_ref = torch.softmax(logits_ref, dim=-1)[0, :, :, P : P + no].view(Hk, rep, nq, no).sum(dim=1)
    assert torch.allclose(st["p_last"], p_ref[:, nq - 1, :], atol=1e-6)
    assert torch.allclose(st["p_tmpl"], p_ref[:, 12 : nq - 1, :].mean(dim=1), atol=1e-6)
    assert torch.allclose(st["p_cnt_topk"], p_ref[:, :12, :].topk(2, dim=1).values.mean(dim=1), atol=1e-6)


def test_judge_layer_selection_cross_scale():
    # 2B: 6 full layers, first 3 active [3, 7, 11] -> skip L3, use L7 (0.30) + L11 (0.70)
    full_2b = [3, 7, 11, 15, 19, 23]
    lay_2b = [{"P": 14, "old": 4000 if j < 3 else 0, "rec": 1024} for j in range(6)]
    assert select_judge_layer_weights(full_2b, lay_2b) == [(7, 0.30), (11, 0.70)]

    # 4B / 9B: 8 full layers, first 4 active [3, 7, 11, 15] -> use L11 (0.30) + L15 (0.70)
    full_4b = [3, 7, 11, 15, 19, 23, 27, 31]
    lay_4b = [{"P": 14, "old": 4000 if j < 4 else 0, "rec": 1024} for j in range(8)]
    assert select_judge_layer_weights(full_4b, lay_4b) == [(11, 0.30), (15, 0.70)]

    # Edge cases: 0, 1, 2, 5 active layers
    assert select_judge_layer_weights(full_2b, [{"P": 14, "old": 0, "rec": 1024}] * 6) == []
    assert select_judge_layer_weights([3, 7], [{"P": 14, "old": 100, "rec": 10}, {"P": 14, "old": 0, "rec": 10}]) == [(3, 1.0)]
    assert select_judge_layer_weights([3, 7], [{"P": 14, "old": 100, "rec": 10}, {"P": 14, "old": 100, "rec": 10}]) == [(7, 1.0)]
    lay_5 = [{"P": 14, "old": 100 if j < 5 else 0, "rec": 10} for j in range(8)]
    assert select_judge_layer_weights(full_4b, lay_5) == [(11, 0.20), (15, 0.40), (19, 0.40)]


def test_chunk_timeline_density_norm_smoothing_and_timestamps():
    nC = 300
    P, no, Hk = 14, 3000, 2
    spans = [(P + i * 10, P + (i + 1) * 10) for i in range(nC)]
    tok2chunk = build_tok2chunk_table(spans, P + nC * 10, torch.device("cpu"))
    assert int(tok2chunk[0]) == -1 and int(tok2chunk[P]) == 0 and int(tok2chunk[P + 10]) == 1

    otok = torch.arange(P, P + no)[None].expand(Hk, -1)
    p_cnt = torch.zeros(Hk, no)
    # Chunk 50 tokens sit at indices [500..510)
    p_cnt[:, 500:510] = 0.25
    st = {
        11: {
            "p_cnt_topk": p_cnt,
            "p_cnt_mean": p_cnt,
            "p_last": torch.zeros_like(p_cnt),
            "p_tmpl": torch.zeros_like(p_cnt),
        }
    }

    cs, per_layer, meta = build_chunk_relevance_timeline(
        st, [(11, 1.0)], {11: otok}, tok2chunk, nC=nC, lam_diff=1.0, smooth_radius=6
    )
    assert int(cs.argmax().item()) == 50
    assert float(cs[53]) > float(cs[150]) and float(cs[47]) > float(cs[150])
    assert 0.0 <= meta["norm_ent"] <= 1.0
    assert abs(float(per_layer[11].sum()) - 1.0) < 1e-5

    # Explicit timestamp parsing and +/-20s anchor boost
    parsed = parse_explicit_timestamps("What happens from 03:20 to 03:25 and at 99:00?", max_sec=float(nC))
    assert parsed == [(200.0, 205.0)]
    cs_ts, _, meta_ts = build_chunk_relevance_timeline(
        st, [(11, 1.0)], {11: otok}, tok2chunk, nC=nC, lam_diff=1.0, smooth_radius=6, ts_intervals=parsed
    )
    assert float(cs_ts[200]) > float(cs_ts[50])
    assert float(cs_ts[180]) > float(cs_ts[100])
    assert float(cs_ts[225]) > float(cs_ts[100])
    assert meta_ts["n_ts_intervals"] == 1


def test_ascending_topk_in_manifold_gather():
    torch.manual_seed(0)
    full_layers = [3, 7, 11, 15, 19, 23]
    P, no, nrec, Hk, D, nC = 14, 4000, 100, 2, 32, 200
    orig_kv = {}
    otok = []
    oscr = []
    for j, li in enumerate(full_layers):
        nj = no if j < 3 else 0
        # Encode exact source column id in dim 0 of K and dim 1 of V so we can assert
        # exact original MRoPE/value preservation and strict ascending order!
        K = torch.randn(1, Hk, P + nj + nrec, D)
        V = torch.randn(1, Hk, P + nj + nrec, D)
        col_ids = torch.arange(P + nj + nrec, dtype=torch.float32)[None, None, :]
        K[:, :, :, 0] = col_ids
        V[:, :, :, 1] = col_ids
        orig_kv[li] = (K, V)
        otok.append(torch.arange(P, P + nj)[None].expand(Hk, -1))
        oscr.append(torch.linspace(0.1, 1.0, nj)[None].expand(Hk, -1).clone() if nj > 0 else torch.zeros(Hk, 0))

    tok2chunk = torch.zeros(P + no + 100, dtype=torch.long)
    tok2chunk[P : P + no] = torch.arange(no) * nC // no

    chunk_smooth = torch.zeros(nC)
    chunk_smooth[40:60] = 5.0
    chunk_smooth[150:160] = 3.0

    # Keep ratio 0.10 -> round(0.10 * 4000) = 400, clamped up to min_keep_tokens = 512
    new_kv, trig, meta = build_qdenoise_kv_view(
        orig_kv,
        full_layers,
        otok,
        oscr,
        tok2chunk,
        P,
        nrec,
        chunk_smooth,
        keep_ratio=0.10,
        min_old_trigger=2048,
        min_keep_tokens=512,
        compression_ratio=29.25,
        min_cr_trigger=10.0,
    )
    assert trig is True
    assert meta["kept_old"] == [512, 512, 512, 0, 0, 0]

    for j, li in enumerate(full_layers):
        K0, V0 = orig_kv[li]
        K1, V1 = new_kv[li]
        if j < 3:
            assert K1.shape == (1, Hk, P + 512 + nrec, D)
            # Prefix 100% bit-identical
            assert torch.equal(K1[:, :, :P, :], K0[:, :, :P, :])
            assert torch.equal(V1[:, :, :P, :], V0[:, :, :P, :])
            # Recent window 100% bit-identical
            assert torch.equal(K1[:, :, -nrec:, :], K0[:, :, -nrec:, :])
            assert torch.equal(V1[:, :, -nrec:, :], V0[:, :, -nrec:, :])
            # Retained old columns strictly ascending and bit-identical to original K, V
            kept_cols = K1[0, :, P : P + 512, 0].long()
            assert bool((kept_cols[:, 1:] > kept_cols[:, :-1]).all())
            for h in range(Hk):
                assert torch.equal(K1[0, h, P : P + 512, :], K0[0, h, kept_cols[h], :])
                assert torch.equal(V1[0, h, P : P + 512, :], V0[0, h, kept_cols[h], :])
        else:
            assert K1 is K0 and V1 is V0


def test_causal_cr_gate_bypass_and_trigger():
    # Short clip: L_stream=6000, L_old=5000, L_rec=950 -> CR ~ 1.008x
    lay_short = [{"P": 14, "old": 5000, "rec": 950}] * 3 + [{"P": 14, "old": 0, "rec": 950}] * 3
    cr_short = compute_stream_compression_ratio(6000, 5000, 950)
    assert abs(cr_short - 6000.0 / 5950.0) < 1e-9
    trig_s10, _, r_s10 = should_trigger_qdenoise(lay_short, 6000, min_old_trigger=2048, min_cr_trigger=10.0)
    trig_s6, _, r_s6 = should_trigger_qdenoise(lay_short, 6000, min_old_trigger=2048, min_cr_trigger=6.0)
    assert not trig_s10 and r_s10 == "below_min_cr"
    assert not trig_s6 and r_s6 == "below_min_cr"

    # Medium clip: L_stream=90000, L_old=14000, L_rec=1000 -> CR = 6.0x (triggers at 6.0, bypasses at 10.0)
    lay_med = [{"P": 14, "old": 14000, "rec": 1000}] * 3 + [{"P": 14, "old": 0, "rec": 1000}] * 3
    trig_m6, cr_m, _ = should_trigger_qdenoise(lay_med, 90000, min_old_trigger=2048, min_cr_trigger=6.0)
    trig_m10, _, _ = should_trigger_qdenoise(lay_med, 90000, min_old_trigger=2048, min_cr_trigger=10.0)
    assert abs(cr_m - 6.0) < 1e-9
    assert trig_m6 is True and trig_m10 is False

    # Long clip: L_stream=300000, L_old=14350, L_rec=1024 -> CR ~ 19.51x (triggers at both 6.0 and 10.0)
    lay_long = [{"P": 14, "old": 14350, "rec": 1024}] * 3 + [{"P": 14, "old": 0, "rec": 1024}] * 3
    trig_l10, cr_l, _ = should_trigger_qdenoise(lay_long, 300000, min_old_trigger=2048, min_cr_trigger=10.0)
    assert trig_l10 is True and cr_l > 19.0

    # Verify read_with_qdenoise bypasses Stage A probe completely when CR < min_cr_trigger
    cfg = QDenoiseConfig(enabled=True, keep_ratio=0.10, min_cr_trigger=10.0, min_old_trigger=2048)
    ctrl = QDenoiseProbeController()
    probe_calls = {"n": 0}

    def fail_if_probed(**kwargs):
        probe_calls["n"] += 1
        raise AssertionError("Stage A probe must be bypassed when CR < min_cr_trigger")

    res = read_with_qdenoise(
        cfg=cfg,
        controller=ctrl,
        lm=fail_if_probed,
        emb=lambda x: x,
        cache=None,
        mp=500,
        sid=torch.tensor([1, 2, 3, 4]),
        content_len=2,
        full_layers=[3, 7, 11, 15, 19, 23],
        lay=lay_med,
        otok=[],
        oscr=[],
        tok2chunk=torch.zeros(10, dtype=torch.long),
        nC=60,
        total_streamed_tokens=90000,
        kv_of_fn=lambda c: {},
        set_kv_fn=lambda c, kv: None,
        lin_states_fn=lambda c: {},
        set_lin_fn=lambda c, st: None,
        base_read_fn=lambda c, m, s: [0.1, 0.2, 0.3, 0.4],
    )
    assert res == [0.1, 0.2, 0.3, 0.4]
    assert probe_calls["n"] == 0


def test_half_depth_early_stop_and_state_restoration():
    torch.manual_seed(123)
    full_layers = [3, 7, 11, 15, 19, 23]
    lin_layers = [0, 1, 2]
    P, no, nrec, nq, Hq, Hk, D, nC = 14, 2400, 64, 16, 4, 2, 16, 120

    kv_map = {}
    otok = []
    oscr = []
    for j, li in enumerate(full_layers):
        nj = no if j < 3 else 0
        kv_map[li] = (torch.randn(1, Hk, P + nj + nrec, D), torch.randn(1, Hk, P + nj + nrec, D))
        otok.append(torch.arange(P, P + nj)[None].expand(Hk, -1))
        oscr.append(torch.rand(Hk, nj))
    cache = _DummyCache(full_layers, kv_map)
    for li in lin_layers:
        cache.layers[li].recurrent_states.fill_(float(li + 1))
        cache.layers[li].conv_states.fill_(float(li + 10))

    orig_kv_snap = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in full_layers}
    orig_lin_snap = {
        li: (cache.layers[li].recurrent_states.clone(), cache.layers[li].conv_states.clone())
        for li in lin_layers
    }

    spans = [(P + i * 20, P + (i + 1) * 20) for i in range(nC)]
    tok2chunk = build_tok2chunk_table(spans, P + nC * 20, torch.device("cpu"))
    lay = [{"P": P, "old": no if j < 3 else 0, "rec": nrec} for j in range(6)]

    ctrl = QDenoiseProbeController()
    visited_in_stage_a = []
    stage_b_kv_lens = {}

    def kv_of(c):
        return {li: (c.layers[li].keys, c.layers[li].values) for li in full_layers}

    def set_kv(c, kv):
        for li, (k, v) in kv.items():
            c.layers[li].keys = k
            c.layers[li].values = v

    def lin_states(c):
        return {li: (c.layers[li].recurrent_states.clone(), c.layers[li].conv_states.clone()) for li in lin_layers}

    def set_lin(c, st):
        for li, (r, cv) in st.items():
            c.layers[li].recurrent_states = r.clone()
            c.layers[li].conv_states = cv.clone()

    def fake_lm(inputs_embeds, position_ids, past_key_values, use_cache=True):
        # Mutate linear state during probe to ensure restoration works
        for li in lin_layers:
            past_key_values.layers[li].recurrent_states.add_(99.0)
        q_dummy = torch.randn(1, Hq, nq, D)
        for li in full_layers:
            visited_in_stage_a.append(li)
            k_cur, v_cur = past_key_values.layers[li].keys, past_key_values.layers[li].values
            k_cat = torch.cat([k_cur, torch.randn(1, Hk, nq, D)], dim=2)
            v_cat = torch.cat([v_cur, torch.randn(1, Hk, nq, D)], dim=2)
            past_key_values.layers[li].keys = k_cat
            past_key_values.layers[li].values = v_cat
            if ctrl.active:
                ctrl.handle_attention(_DummyAttnModule(li, D**-0.5), q_dummy, k_cat, v_cat, _dummy_sdpa)
        return None

    def fake_base_read(c, mp, sid):
        for li in full_layers:
            stage_b_kv_lens[li] = int(c.layers[li].keys.shape[2])
        return [0.25, 0.5, 0.75, 1.0]

    cfg = QDenoiseConfig(enabled=True, keep_ratio=0.10, min_cr_trigger=10.0, min_old_trigger=2048, min_keep_tokens=512)
    out = read_with_qdenoise(
        cfg=cfg,
        controller=ctrl,
        lm=fake_lm,
        emb=lambda x: torch.zeros(1, x.shape[1], D),
        cache=cache,
        mp=5000,
        sid=torch.arange(nq),
        content_len=8,
        full_layers=full_layers,
        lay=lay,
        otok=otok,
        oscr=oscr,
        tok2chunk=tok2chunk,
        nC=nC,
        total_streamed_tokens=50000,  # CR = 50000 / (2400 + 64) = 20.29x >= 10x
        kv_of_fn=kv_of,
        set_kv_fn=set_kv,
        lin_states_fn=lin_states,
        set_lin_fn=set_lin,
        base_read_fn=fake_base_read,
        question_stem="What color is the shirt?",
    )
    assert out == [0.25, 0.5, 0.75, 1.0]
    # Stage A MUST stop immediately after deepest judge layer (li=11), never visiting 15, 19, 23!
    assert visited_in_stage_a == [3, 7, 11]
    assert ctrl.active is False
    # Stage B MUST see compact-gathered KV (P + 512 + nrec on store layers, unchanged on deep layers)
    for j, li in enumerate(full_layers):
        expected_len = (P + 512 + nrec) if j < 3 else (P + nrec)
        assert stage_b_kv_lens[li] == expected_len
    # Original cache KV and DeltaNet states MUST be restored bit-identically
    for li in full_layers:
        assert torch.equal(cache.layers[li].keys, orig_kv_snap[li][0])
        assert torch.equal(cache.layers[li].values, orig_kv_snap[li][1])
    for li in lin_layers:
        assert torch.equal(cache.layers[li].recurrent_states, orig_lin_snap[li][0])
        assert torch.equal(cache.layers[li].conv_states, orig_lin_snap[li][1])


def test_boundary_lengths_and_edge_cases():
    # nq == 1 and no template tokens -> p_tmpl must be exact zeros
    P, no, nrec, nq, Hq, Hk, D = 14, 32, 8, 1, 4, 2, 16
    q = torch.randn(1, Hq, nq, D)
    k = torch.randn(1, Hk, P + no + nrec + nq, D)
    st = compute_probe_token_stats(q, k, scaling=D**-0.5, prefix_len=P, n_old=no, content_len=1, topk_q=4)
    assert torch.equal(st["p_tmpl"], torch.zeros(Hk, no))
    assert torch.allclose(st["p_cnt_topk"], st["p_last"], atol=1e-6)

    # nC == 1, smooth_radius == 0
    otok_1 = torch.arange(P, P + no)[None].expand(Hk, -1)
    t2c_1 = torch.zeros(P + no + 1, dtype=torch.long)
    cs1, _, meta1 = build_chunk_relevance_timeline(
        {7: st}, [(7, 1.0)], {7: otok_1}, t2c_1, nC=1, smooth_radius=0
    )
    assert cs1.shape == (1,) and meta1["norm_ent"] == 1.0

    # below min_old_trigger -> untouched passthrough
    orig_kv = {3: (torch.randn(1, Hk, P + 100 + nrec, D), torch.randn(1, Hk, P + 100 + nrec, D))}
    kv_out, trig, info = build_qdenoise_kv_view(
        orig_kv,
        [3],
        [torch.arange(P, P + 100)[None].expand(Hk, -1)],
        [torch.rand(Hk, 100)],
        torch.zeros(P + 100, dtype=torch.long),
        P,
        nrec,
        torch.ones(10),
        keep_ratio=0.10,
        min_old_trigger=2048,
    )
    assert trig is False and info["reason"] == "below_min_old"
    assert kv_out[3][0] is orig_kv[3][0]

    # compute_content_len clamping
    class _FakeTok:
        def encode(self, txt, add_special_tokens=False):
            return list(range(len(txt.split())))

    assert compute_content_len(_FakeTok(), "a b c d", full_len=10) == 4
    assert compute_content_len(_FakeTok(), "a b c d e f g h i j", full_len=5) == 3
    assert compute_content_len(_FakeTok(), "", full_len=1) == 1


def test_upstream_ast_and_inspect_getsource_anchors():
    files = [
        _OVO_DIR / "qdenoise_opt.py",
        _OVO_DIR / "m100lib.py",
        _OVO_DIR / "m150.py",
        _OVO_DIR / "m153.py",
        Path(__file__).resolve(),
    ]
    for p in files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    m100_src = (_OVO_DIR / "m100lib.py").read_text(encoding="utf-8")
    # Preserve every inspect.getsource anchor relied on by m111g, m152, m153, m154, m154g, m160
    assert "def stream100(" in m100_src
    assert "assert tot <= btot, ('budget', k, tot, btot)" in m100_src
    assert "cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)" in m100_src
    lay_anchor = "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]"
    assert m100_src.count(lay_anchor) == 1

    # Simulate upstream inspect.getsource patching (m111g + m153/m154) and verify valid AST & meta_out preservation
    s_idx = m100_src.index("@torch.no_grad()\ndef stream100(")
    e_idx = m100_src.index("\nclass Proj100(")
    fn_src = m100_src[s_idx:e_idx]
    m111g_src = fn_src.replace("def stream100(", "def stream100b(").replace(
        lay_anchor,
        "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok), otok=otok[j].clone(), rtok=rtok.clone()) for j in range(NL)]",
    )
    ast.parse(m111g_src)
    m154_src = (
        fn_src.replace("def stream100", "def stream152")
        .replace("assert tot <= btot, ('budget', k, tot, btot)", "assert tot <= max(btot, NL * MBUD), ('budget', k, tot, btot)")
        .replace("def stream152", "def stream154")
        .replace("cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)", "cscr = torch.cat([oscr[j], RETSC(ruse[j][:, :nf], lv, NKV)], 1)")
    )
    assert "meta_out=None" in m154_src and "RETSC(" in m154_src and "max(btot, NL * MBUD)" in m154_src
    ast.parse(m154_src)

    # Verify default-off CLI flags in m150.py and m153.py
    for fname in ("m150.py", "m153.py"):
        src = (_OVO_DIR / fname).read_text(encoding="utf-8")
        assert "'--qdenoise', action='store_true'" in src
        assert "'--qdenoise-mode', choices=('hard', 'soft', 'bayes_kl_gated', 'bayes_logprior'), default='hard'" in src
        assert "'--qdenoise-keep-ratio', type=float, default=0.10" in src
        assert "'--qdenoise-min-cr', type=float, default=10.0" in src


def test_bayes_auto_layer_selection_arbitrary_depths():
    # Qwen3.5-2B: 24 layers, FULL=[3,7,11,15,19,23], active=[3,7,11]
    # 1-based relative depths: 4/24=0.167, 8/24=0.333, 12/24=0.500 -> [11]
    sel_2b = select_mid_depth_judge_layers([3, 7, 11, 15, 19, 23], [14000, 14000, 14000, 0, 0, 0], 24)
    assert sel_2b == [11]

    # Qwen3.5-4B / 9B: 32 layers, FULL=[3,7,11,15,19,23,27,31], active=[3,7,11,15]
    # 1-based relative depths: 4/32=0.125, 8/32=0.250, 12/32=0.375, 16/32=0.500 -> [11, 15]
    sel_4b9b = select_mid_depth_judge_layers(
        [3, 7, 11, 15, 19, 23, 27, 31], [14000, 14000, 14000, 14000, 0, 0, 0, 0], 32
    )
    assert sel_4b9b == [11, 15]

    # Arbitrary 64-layer hybrid model (16 full layers, first 8 active)
    full64 = [4 * i + 3 for i in range(16)]
    old64 = [8000] * 8 + [0] * 8
    assert select_mid_depth_judge_layers(full64, old64, 64) == [23, 27, 31]

    # Dense 28-layer model (all active)
    sel_dense = select_mid_depth_judge_layers(list(range(28)), [4000] * 28, 28)
    assert all(0.35 <= (li + 1) / 28.0 <= 0.70 for li in sel_dense) and len(sel_dense) == 10

    # Fallbacks: empty window (picks non-first closest to 0.5), single active, zero active
    assert select_mid_depth_judge_layers([2, 6, 20], [5000, 5000, 0], 32) == [6]
    assert select_mid_depth_judge_layers([3, 7], [5000, 0], 32) == [3]
    assert select_mid_depth_judge_layers([3, 7], [0, 0], 32) == []


def test_orthogonal_projection_and_kl_auto_weighting():
    torch.manual_seed(42)
    N = 1000
    p_tmpl = torch.zeros(2, N)
    p_tmpl[:, 5] = 0.40
    p_tmpl[:, 12] = 0.25
    # Arbitrary scale factor 3.7x on visual sinks + orthogonal evidence at token 300
    p_cnt = 3.7 * p_tmpl.clone()
    p_cnt[:, 300] = 0.15

    r, lam = orthogonal_denoise_attention(p_cnt, p_tmpl)
    assert torch.allclose(lam, torch.full_like(lam, 3.7), atol=1e-4)
    assert float(r[:, 5].abs().max()) < 1e-5
    assert float(r[:, 12].abs().max()) < 1e-5
    assert torch.allclose(r[:, 300], torch.full((2,), 0.15), atol=1e-5)

    # Zero-template fallback produces no NaN and keeps p_cnt untouched
    r0, lam0 = orthogonal_denoise_attention(p_cnt, torch.zeros_like(p_tmpl))
    assert torch.isfinite(r0).all() and torch.allclose(lam0, torch.zeros_like(lam0))
    assert torch.allclose(r0, p_cnt)

    # Per-layer KL auto weighting focuses on the sharp layer over the flat noisy layer
    nC = 200
    P, no, Hk = 14, 2000, 2
    otok = torch.arange(P, P + no)[None].expand(Hk, -1)
    tok2chunk = torch.zeros(P + no + 10, dtype=torch.long)
    tok2chunk[P : P + no] = torch.arange(no) % nC

    p_flat = torch.full((Hk, no), 0.001)
    p_sharp = torch.zeros((Hk, no))
    p_sharp[:, 80::nC] = 0.25
    zero_t = torch.zeros((Hk, no))

    probe_stats = {
        11: {"p_cnt_max": p_flat, "p_cnt_mean": p_flat, "p_last": p_flat, "p_tmpl": zero_t},
        15: {"p_cnt_max": p_sharp, "p_cnt_mean": p_sharp, "p_last": p_sharp, "p_tmpl": zero_t},
    }
    cs, meta = build_paramfree_chunk_timeline(
        probe_stats, [11, 15], {11: otok, 15: otok}, tok2chunk, nC=nC, smooth_radius=6
    )
    assert meta["layer_kls"][15] > 4.0 and meta["layer_kls"][11] < 1e-4
    assert meta["layer_weights"][15] > 0.999 and meta["layer_weights"][11] < 0.001
    assert int(cs.argmax().item()) == 80

    # Explicit timestamp anchor protection (+/-20s)
    cs_ts, meta_ts = build_paramfree_chunk_timeline(
        probe_stats, [11, 15], {11: otok, 15: otok}, tok2chunk, nC=nC, smooth_radius=6, ts_intervals=[(150.0, 155.0)]
    )
    assert float(cs_ts[150]) > float(cs_ts[80]) and meta_ts["n_ts_intervals"] == 1


def test_continuous_cr_scale_and_bayes_logprior_invariants():
    # Step-free C0 continuity: exact 0.0 for CR <= 1.2, monotone on (1.2, 10.0), exact 1.0 for CR >= 10.0
    assert compute_continuous_cr_scale(1.0) == 0.0
    assert compute_continuous_cr_scale(1.01) == 0.0
    assert compute_continuous_cr_scale(1.20) == 0.0
    assert 0.0 < compute_continuous_cr_scale(1.201) < 1e-3
    vals = [compute_continuous_cr_scale(cr) for cr in [1.2, 1.5, 2.0, 4.0, 6.0, 8.0, 10.0]]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    assert abs(compute_continuous_cr_scale(10.0) - 1.0) < 1e-9
    assert compute_continuous_cr_scale(32.18) == 1.0

    torch.manual_seed(123)
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    P, no, Hk, nC = 14, 4000, 2, 200
    otok = [
        torch.arange(P, P + (no if j < 4 else 0))[None].expand(Hk, -1)
        for j in range(len(full_layers))
    ]
    tok2chunk = torch.zeros(P + no + 100, dtype=torch.long)
    tok2chunk[P : P + no] = torch.arange(no) * nC // no

    cs_peak = torch.zeros(nC)
    cs_peak[40:50] = 1.0
    cs_flat = torch.ones(nC)

    # 1) Short-clip bypass (CR=1.01 <= 1.2) -> exact zero-overhead bypass
    b_s, trig_s, m_s = build_bayes_logprior_bias(
        full_layers, otok, tok2chunk, P, cs_peak, compression_ratio=1.01, kl_gated=True
    )
    assert trig_s is False and b_s is None and m_s["reason"] == "cr_bypass"

    # 2) Additive log-prior bias == multiplicative Bayesian power prior pi_tilde^s
    cr_med = 4.0
    s_med = compute_continuous_cr_scale(cr_med)
    b_m, trig_m, _ = build_bayes_logprior_bias(
        full_layers, otok, tok2chunk, P, cs_peak, compression_ratio=cr_med,
        kl_gated=False, unif_mix_alpha=0.05, bias_clamp=10.0,
    )
    assert trig_m is True and set(b_m.keys()) == {3, 7, 11, 15}
    raw_logits = torch.randn(Hk, no)
    _, bh = b_m[11]
    p_add = torch.softmax(raw_logits + bh, dim=-1)
    c_idx = tok2chunk[otok[2]]
    raw_s = cs_peak[c_idx]
    pi_q = raw_s / raw_s.sum(dim=1, keepdim=True)
    pi_tilde = 0.95 * pi_q + 0.05 * (1.0 / float(no))
    p_mul = torch.softmax(raw_logits, dim=-1) * (pi_tilde ** s_med)
    p_mul = p_mul / p_mul.sum(dim=-1, keepdim=True)
    assert torch.allclose(p_add, p_mul, atol=1e-5)

    # 3) Flat distribution reverts to exact 0.0 bias (plain equivalence)
    b_f, _, m_f = build_bayes_logprior_bias(
        full_layers, otok, tok2chunk, P, cs_flat, compression_ratio=25.0, kl_gated=True
    )
    assert float(b_f[11][1].abs().max()) < 1e-6 and m_f["g_eff_mean"] < 1e-5

    # 4) Per-question entropy/KL gate g_eff = 1 - exp(-D_KL) differentiates peaked vs mild queries
    cs_mild = torch.ones(nC) * 0.5
    cs_mild[40:60] = 1.5
    b_p, _, m_p = build_bayes_logprior_bias(
        full_layers, otok, tok2chunk, P, cs_peak, compression_ratio=25.0, kl_gated=True
    )
    _, _, m_mild = build_bayes_logprior_bias(
        full_layers, otok, tok2chunk, P, cs_mild, compression_ratio=25.0, kl_gated=True
    )
    assert m_p["g_eff_mean"] > 0.90 and 0.01 < m_mild["g_eff_mean"] < 0.20
    assert abs(m_p["g_eff_mean"] - (1.0 - math.exp(-m_p["tok_kl_nats"]))) < 1e-3
    for li, (s0, bh_) in b_p.items():
        assert s0 == P and bh_.shape == (Hk, no)
        assert torch.isfinite(bh_).all() and float(bh_.min()) >= -3.0001 and float(bh_.max()) <= 3.0001


def test_bayes_kl_gated_end_to_end_read_and_short_bypass():
    torch.manual_seed(7)
    # 32-layer 4B/9B layout: FULL=[3,7,11,15,19,23,27,31], first 4 active -> auto-selects [11, 15]
    full_layers = [3, 7, 11, 15, 19, 23, 27, 31]
    lin_layers = [0, 1, 2]
    P, no, nrec, nq, Hq, Hk, D, nC = 14, 1600, 64, 16, 4, 2, 16, 100

    kv_map = {}
    otok = []
    oscr = []
    for j, li in enumerate(full_layers):
        nj = no if j < 4 else 0
        kv_map[li] = (torch.randn(1, Hk, P + nj + nrec, D), torch.randn(1, Hk, P + nj + nrec, D))
        otok.append(torch.arange(P, P + nj)[None].expand(Hk, -1))
        oscr.append(torch.rand(Hk, nj))
    cache = _DummyCache(full_layers, kv_map)
    for li in lin_layers:
        cache.layers[li].recurrent_states.fill_(float(li + 1))
        cache.layers[li].conv_states.fill_(float(li + 5))

    orig_kv_snap = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in full_layers}
    orig_lin_snap = {
        li: (cache.layers[li].recurrent_states.clone(), cache.layers[li].conv_states.clone())
        for li in lin_layers
    }

    spans = [(P + i * 16, P + (i + 1) * 16) for i in range(nC)]
    tok2chunk = build_tok2chunk_table(spans, P + nC * 16, torch.device("cpu"))
    lay = [{"P": P, "old": no if j < 4 else 0, "rec": nrec} for j in range(8)]

    def kv_of(c):
        return {li: (c.layers[li].keys, c.layers[li].values) for li in full_layers}

    def set_kv(c, kv):
        for li, (k, v) in kv.items():
            c.layers[li].keys = k
            c.layers[li].values = v

    def lin_states(c):
        return {li: (c.layers[li].recurrent_states.clone(), c.layers[li].conv_states.clone()) for li in lin_layers}

    def set_lin(c, st):
        for li, (r, cv) in st.items():
            c.layers[li].recurrent_states = r.clone()
            c.layers[li].conv_states = cv.clone()

    # 1) Short-clip bypass (CR = 1680 / (1600 + 64) = 1.0096 <= 1.2) -> zero probe calls, zero bias
    ctrl = QDenoiseProbeController()
    cfg_bayes = QDenoiseConfig(enabled=True, mode="bayes_kl_gated")
    probe_calls = {"n": 0}

    def fail_lm(**kwargs):
        probe_calls["n"] += 1
        raise AssertionError("Stage A probe must be bypassed when CR <= 1.2")

    out_short = read_with_qdenoise(
        cfg=cfg_bayes,
        controller=ctrl,
        lm=fail_lm,
        emb=lambda x: torch.zeros(1, x.shape[1], D),
        cache=cache,
        mp=1680,
        sid=torch.arange(nq),
        content_len=8,
        full_layers=full_layers,
        lay=lay,
        otok=otok,
        oscr=oscr,
        tok2chunk=tok2chunk,
        nC=nC,
        total_streamed_tokens=1680,
        kv_of_fn=kv_of,
        set_kv_fn=set_kv,
        lin_states_fn=lin_states,
        set_lin_fn=set_lin,
        base_read_fn=lambda c, m, s: [0.5, 0.25, 0.15, 0.10],
        num_hidden_layers=32,
    )
    assert out_short == [0.5, 0.25, 0.15, 0.10]
    assert probe_calls["n"] == 0 and ctrl.active is False and ctrl.bias_active is False

    # 2) Triggered long stream (CR = 40000 / (1600 + 64) = 24.04x >= 10.0) -> Stage A stops at L15, Stage B applies bias
    visited_stage_a = []
    stage_b_bias_layers = []
    stage_b_kv_lens = {}

    def fake_lm(inputs_embeds, position_ids, past_key_values, use_cache=True):
        for li in lin_layers:
            past_key_values.layers[li].recurrent_states.add_(77.0)
        q_dummy = torch.randn(1, Hq, nq, D)
        for li in full_layers:
            visited_stage_a.append(li)
            k_cur, v_cur = past_key_values.layers[li].keys, past_key_values.layers[li].values
            k_cat = torch.cat([k_cur, torch.randn(1, Hk, nq, D)], dim=2)
            v_cat = torch.cat([v_cur, torch.randn(1, Hk, nq, D)], dim=2)
            past_key_values.layers[li].keys = k_cat
            past_key_values.layers[li].values = v_cat
            if ctrl.active:
                ctrl.handle_attention(_DummyAttnModule(li, D**-0.5), q_dummy, k_cat, v_cat, _dummy_sdpa)
        return None

    def fake_base_read(c, mp, sid):
        assert ctrl.bias_active is True
        q_dummy = torch.randn(1, Hq, nq, D)
        for li in full_layers:
            stage_b_kv_lens[li] = int(c.layers[li].keys.shape[2])
            if ctrl.has_bias(li):
                stage_b_bias_layers.append(li)
                k_cat = torch.cat([c.layers[li].keys, torch.randn(1, Hk, nq, D)], dim=2)
                v_cat = torch.cat([c.layers[li].values, torch.randn(1, Hk, nq, D)], dim=2)
                out_attn, _ = ctrl.handle_bias_attention(
                    _DummyAttnModule(li, D**-0.5), q_dummy, k_cat, v_cat, _dummy_sdpa
                )
                assert out_attn.shape == (1, nq, Hq, D) and torch.isfinite(out_attn).all()
        return [0.1, 0.7, 0.1, 0.1]

    out_long = read_with_qdenoise(
        cfg=cfg_bayes,
        controller=ctrl,
        lm=fake_lm,
        emb=lambda x: torch.zeros(1, x.shape[1], D),
        cache=cache,
        mp=40000,
        sid=torch.arange(nq),
        content_len=8,
        full_layers=full_layers,
        lay=lay,
        otok=otok,
        oscr=oscr,
        tok2chunk=tok2chunk,
        nC=nC,
        total_streamed_tokens=40000,
        kv_of_fn=kv_of,
        set_kv_fn=set_kv,
        lin_states_fn=lin_states,
        set_lin_fn=set_lin,
        base_read_fn=fake_base_read,
        question_stem="What happens in the kitchen?",
        num_hidden_layers=32,
    )
    assert out_long == [0.1, 0.7, 0.1, 0.1]
    # Stage A MUST stop immediately after layer 15 (auto-selected [11, 15] on 32L), never visiting 19/23/27/31!
    assert visited_stage_a == [3, 7, 11, 15]
    # Stage B applies soft bias to all 4 active store layers with ZERO hard token deletion!
    assert stage_b_bias_layers == [3, 7, 11, 15]
    for j, li in enumerate(full_layers):
        expected_len = (P + no + nrec) if j < 4 else (P + nrec)
        assert stage_b_kv_lens[li] == expected_len
    # Controller and cache MUST be cleanly restored after Stage B
    assert ctrl.active is False and ctrl.bias_active is False and ctrl.bias_map == {}
    for li in full_layers:
        assert torch.equal(cache.layers[li].keys, orig_kv_snap[li][0])
        assert torch.equal(cache.layers[li].values, orig_kv_snap[li][1])
    for li in lin_layers:
        assert torch.equal(cache.layers[li].recurrent_states, orig_lin_snap[li][0])
        assert torch.equal(cache.layers[li].conv_states, orig_lin_snap[li][1])

    # 3) Verify fixed-config soft bias helper builds exact +0.5 / 0.0 / -3.0 tiers
    b_soft, trig_soft = build_qdenoise_soft_bias(
        full_layers, otok, tok2chunk, P, torch.linspace(0.0, 1.0, nC),
        min_old_trigger=512, compression_ratio=20.0, min_cr_trigger=10.0,
    )
    assert trig_soft is True and set(b_soft.keys()) == {3, 7, 11, 15}
    vals_u = torch.unique(b_soft[11][1]).tolist()
    assert sorted(round(v, 2) for v in vals_u) == [-3.0, 0.0, 0.5]
