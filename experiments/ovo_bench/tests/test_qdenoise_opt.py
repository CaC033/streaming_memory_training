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
    build_chunk_relevance_timeline,
    build_qdenoise_kv_view,
    build_tok2chunk_table,
    compute_content_len,
    compute_probe_token_stats,
    compute_stream_compression_ratio,
    parse_explicit_timestamps,
    read_with_qdenoise,
    select_judge_layer_weights,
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
        assert "'--qdenoise-keep-ratio', type=float, default=0.10" in src
        assert "'--qdenoise-min-cr', type=float, default=10.0" in src
