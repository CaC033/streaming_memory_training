"""Fork-encoded caption memory, step 1 (streaming). Ideation run 5, shortlist items 1+2 (report ideation_run5_report.md v2).
Hypothesis 1: caption KV computed by teacher-forcing each self-caption in a throw-away fork of the visual stream (4K window + carried
DeltaNet state; nothing written back) is read better by the visual answer pass than caption KV from a separate text-only pass.
Hypothesis 2: a separate caption-only gated-delta-rule state, written from the fork's caption keys/values/gates, carries video content that
adds accuracy when superposed (de-meaned) on the visual DeltaNet state at answer time.
Per video, one streaming pass (1 fps, 16 s chunks, 4096 window, as uni_cache.py). After each chunk k, two forks: own caption of chunk k,
and the other video's captions cut/extended to the own token length (ms-56 control). Each fork: caption tokens at positions maxpos(k)+1..,
forward with the stream cache, keep caption K/V at the 8 full-attention layers, update a separate caption state per DeltaNet layer
(gated delta rule with the fork's q/k/v/g/beta, initial = that caption state), then restore the stream cache exactly.
Token selection for the bounded caption store = the ms-56 text-stream selection (2048 window + 2048 by later use), so the fork store holds
exactly the same caption tokens as the text-pass store; only where their K/V were computed differs.
Also gate diagnostic (text-only, own text stream): own; other; own KV + other-video text state; own KV + zero state; own state without
caption KV; other state without caption KV.
Saves results/lvb_forkcap/<v>_mem.pt (selected fork KV own/other + positions, text-pass KV own/other, end states) and q rows (gate arms)."""
import os, sys, json, time, math, copy, argparse, re, collections
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--wt', type=int, default=2048)
ap.add_argument('--st', type=int, default=2048); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--check', action='store_true')
args = ap.parse_args(); OD = os.path.dirname(args.out); os.makedirs(OD, exist_ok=True)
import memc
from memc3 import *
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
ALLV = sorted(byv)
NCAP = {v: len(json.load(open(f'results/lvb_cap/{v}.json'))['captions']) for v in ALLV}
def other_of(v):
    i = ALLV.index(v)
    for j in range(1, len(ALLV)):
        u = ALLV[(i + j) % len(ALLV)]
        if NCAP[u] >= NCAP[v]: return u
    return ALLV[(i + 1) % len(ALLV)]
OTHER = {v: other_of(v) for v in ALLV}   # identical rule to lvb_textstream.py
vids = args.videos.split(':') if args.videos else ALLV
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
# ---- Gated DeltaNet forward with an optional side write into a separate caption state (same computation as memc.gdn_forward)
FORK = {'on': False, 'S': None}
ORIG = memc.ORIG
def gdn_forward_fork(self, hidden_states, cache_params=None, attention_mask=None):
    B, L, _ = hidden_states.shape
    if not (cache_params is not None and cache_params.has_previous_state(self.layer_idx) and L > 1):
        return ORIG(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)
    layer = cache_params.layers[self.layer_idx]; Kc = self.conv_kernel_size
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states); a = self.in_proj_a(hidden_states)
    xin = torch.cat([layer.conv_states[..., 1:].to(mixed.dtype), mixed], -1)
    layer.conv_states = xin[..., -Kc:].detach().to(layer.conv_states.dtype).clone()
    mixed = F.silu(self.conv1d(xin)[..., Kc - 1:Kc - 1 + L]).transpose(1, 2)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(B, L, -1, self.head_k_dim); k = k.reshape(B, L, -1, self.head_k_dim); v = v.reshape(B, L, -1, self.head_v_dim)
    beta = b.sigmoid(); g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2); k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    o, last = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=layer.recurrent_states.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    if FORK['on']:
        S0 = FORK['S'].get(self.layer_idx)
        if S0 is None: S0 = torch.zeros_like(layer.recurrent_states)
        _, Sc = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=S0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
        FORK['S'][self.layer_idx] = Sc.detach()
    cache_params.update_recurrent_state(last.detach(), self.layer_idx)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
    return self.out_proj(o)
memc.GDN.forward = gdn_forward_fork
LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
# ---- helpers copied from lvb_textstream.py (unchanged semantics)
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(post, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer({'post': post}, cache, mp, q)[0][:4].log_softmax(0)
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); return lg
def cat(a, b):
    if a is None: return b
    if b is None: return a
    return [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(a, b)]
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': 'Notes written while watching a long video, in time order:@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
TPRE, TPOST = tmpl.split('@@Q@@')
def cap_tokens(C, Cother=None):
    out = []
    for k in range(len(C["captions"])):
        a_, b_ = C["chunk_times"][k]; pre = proc.tokenizer.encode(f"\nFrom {mmss(a_)} to {mmss(b_)}: ", add_special_tokens=False)
        mine = proc.tokenizer.encode(C["captions"][k].strip(), add_special_tokens=False)
        if Cother is None: body = mine
        else:
            body = []; j = k
            while len(body) < len(mine):
                body += proc.tokenizer.encode(Cother["captions"][j % len(Cother["captions"])].strip() + " ", add_special_tokens=False); j += 1
            body = body[:len(mine)]
        out.append(pre + body)
    return out
def text_stream(TOK, mp):
    """lvb_textstream.text_stream with token-selection tracking. Returns text cache, caption KV (store + window, read order), store KV,
    last text position, prefix length P, selection list [(chunk k, token index tensor)] in read order."""
    ids0 = torch.tensor(proc.tokenizer.encode(TPRE, add_special_tokens=False), device=DEV)
    base = max(0, mp - len(ids0) - sum(len(t) for t in TOK))
    p0 = (base + torch.arange(len(ids0), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids0[None]), position_ids=p0, use_cache=True).past_key_values; P = len(ids0); pos = base + P; win = []; use = {}; store = []
    for k in range(len(TOK)):
        ids = torch.tensor(TOK[k], device=DEV); n = len(ids); p = (pos + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        CAP['on'] = True; CAP['H'] = {}; cache = lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values; CAP['on'] = False; H = CAP['H']
        pos += n; win.append((k, n)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        for kk in pos_in:
            if kk == k: continue
            o0, o1 = pos_in[kk]; tot = 0
            for li in FULL: tot = tot + att(queries(H, li, p, n=min(128, n)), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
            use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, args.wt)
        if len(keep) < len(win):
            for kk, nn_ in win:
                if kk in {x for x, _ in keep}: continue
                o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                store.append((u.float().cpu(), [(cache.layers[li].keys[0, :, o0:o1].half().cpu(), cache.layers[li].values[0, :, o0:o1].half().cpu()) for li in FULL], kk, torch.arange(o1 - o0)))
                if sum(len(s[0]) for s in store) > 2 * args.st: store = prune(store)
            apply_keep(cache, win, keep, P); win = keep
    store = prune(store)
    mem = None if not store else [(torch.cat([s[1][j][0] for s in store], 1)[None].to(DEV, torch.bfloat16), torch.cat([s[1][j][1] for s in store], 1)[None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    win_kv = [(cache.layers[li].keys[:, :, P:].clone(), cache.layers[li].values[:, :, P:].clone()) for li in FULL]
    sel = [(s[2], s[3]) for s in store] + [(kk, torch.arange(nn_)) for kk, nn_ in win]
    start = np.cumsum([0] + [len(x) for x in TOK]); tpos = torch.cat([base + P + int(start[kk]) + ix for kk, ix in sel])
    n_store = sum(len(s[3]) for s in store)
    return cache, cat(mem, win_kv), mem, pos - 1, P, sel, tpos, n_store
def prune(store):
    if not store: return store
    sc = torch.cat([s[0] for s in store])
    if len(sc) <= args.st: return store
    keep = torch.zeros(len(sc), dtype=torch.bool); keep[sc.topk(args.st).indices] = True; out = []; o = 0
    for u, kv, kk, ix in store:
        m = keep[o:o + len(u)]; o += len(u)
        if m.any(): out.append((u[m], [(K[:, m], V[:, m]) for K, V in kv], kk, ix[m]))
    return out
def build_video(v):   # identical to uni_cache.py
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tm = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tm.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def fork_caption(cache, ids, p0, S):
    st = snapshot(cache); n = len(ids); p = (p0 + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    FORK['on'] = True; FORK['S'] = S
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values
    FORK['on'] = False
    kv = [(cache.layers[li].keys[0, :, -n:].half().cpu(), cache.layers[li].values[0, :, -n:].half().cpu()) for li in FULL]
    restore(cache, st); return cache, kv, p[0, 0].cpu()
def stream(S, T, TOKS, forks=True):
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); win = []
    FK = [[None] * nC for _ in TOKS]; FP = [[None] * nC for _ in TOKS]; SC = [{} for _ in TOKS]
    for k in range(nC):
        a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
        if forks:
            mpk = maxpos(S, k)
            for w, TOK in enumerate(TOKS):
                cache, kv, pp = fork_caption(cache, torch.tensor(TOK[k], device=DEV), mpk + 1, SC[w]); FK[w][k] = kv; FP[w][k] = pp
        win.append((k, b - a)); keep = keep_recent(win, W)
        if len(keep) < len(win): apply_keep(cache, win, keep, P); win = keep
    return cache, FK, FP, SC
def gather(FKw, FPw, sel):
    K = [torch.cat([FKw[k][j][0][:, ix] for k, ix in sel], 1) for j in range(len(FULL))]; V = [torch.cat([FKw[k][j][1][:, ix] for k, ix in sel], 1) for j in range(len(FULL))]
    return [(k_[None], v_[None]) for k_, v_ in zip(K, V)], torch.cat([FPw[k][ix] for k, ix in sel])
def states(cache): return {i: (cache.layers[i].recurrent_states.cpu(), cache.layers[i].conv_states.cpu()) for i in LIN}
def swap_states(cache, stt):
    c2 = copy.deepcopy(cache)
    for i in LIN: c2.layers[i].recurrent_states, c2.layers[i].conv_states = stt[i][0].to(DEV), stt[i][1].to(DEV)
    return c2
def zero_states(cache):
    c2 = copy.deepcopy(cache)
    for i in LIN: c2.layers[i].recurrent_states = torch.zeros_like(c2.layers[i].recurrent_states); c2.layers[i].conv_states = torch.zeros_like(c2.layers[i].conv_states)
    return c2
def prefix_only(cache, P):
    c2 = copy.deepcopy(cache)
    for li in FULL: c2.layers[li].keys = c2.layers[li].keys[:, :, :P]; c2.layers[li].values = c2.layers[li].values[:, :, :P]
    return c2
def L_(x): return x.cpu().numpy().round(4).tolist()
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); C = json.load(open(f'results/lvb_cap/{v}.json')); Co = json.load(open(f'results/lvb_cap/{OTHER[v]}.json'))
    assert len(C['captions']) == nC, (len(C['captions']), nC)
    TOK_own = cap_tokens(C); TOK_oth = cap_tokens(C, Co); t1 = time.time()
    with torch.no_grad():
        cache, FK, FP, SC = stream(S, T, [TOK_own, TOK_oth]); mp = maxpos(S, nC - 1); t2 = time.time()
        chk = None
        if args.check:   # visual stream must be bit-identical to a run without forks
            c0, _, _, _ = stream(S, T, [], forks=False)
            chk = dict(state_maxdiff=max(float((c0.layers[i].recurrent_states.float() - cache.layers[i].recurrent_states.float()).abs().max()) for i in LIN), state_equal=all(torch.equal(c0.layers[i].recurrent_states, cache.layers[i].recurrent_states) and torch.equal(c0.layers[i].conv_states, cache.layers[i].conv_states) for i in LIN),
                       keys_equal=all(torch.equal(c0.layers[li].keys, cache.layers[li].keys) for li in FULL))
            print('CHECK', chk, flush=True); del c0
        vst = states(cache); del cache; torch.cuda.empty_cache()
        tc_own, tkv_own, ts_own, tmp_own, Pt, sel_own, tpos_own, ns_own = text_stream(TOK_own, mp); tc_oth, tkv_oth, ts_oth, tmp_oth, _, sel_oth, tpos_oth, ns_oth = text_stream(TOK_oth, mp); t3 = time.time()
        fkv_own, fpos_own = gather(FK[0], FP[0], sel_own); fkv_oth, fpos_oth = gather(FK[1], FP[1], sel_oth)
        assert fkv_own[0][0].shape[2] == tkv_own[0][0].shape[2] == len(tpos_own) and fkv_oth[0][0].shape[2] == tkv_oth[0][0].shape[2] == len(tpos_oth)
        assert all(torch.isfinite(k_.float()).all() and torch.isfinite(v_.float()).all() for k_, v_ in fkv_own + fkv_oth)
        st_own = states(tc_own); st_oth = states(tc_oth)
        tc_swap = swap_states(tc_own, st_oth); tc_zero = zero_states(tc_own); tc_po = prefix_only(tc_own, Pt); tc_px = prefix_only(tc_oth, Pt)
        rows = []
        for x in byv[v]:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x.get('qtype'), res={})
            r['res']['text own'] = L_(ask(TPOST, tc_own, ts_own, tmp_own, q)); r['res']['text other'] = L_(ask(TPOST, tc_oth, ts_oth, tmp_oth, q))
            r['res']['text own KV + other state'] = L_(ask(TPOST, tc_swap, ts_own, tmp_own, q)); r['res']['text own KV + zero state'] = L_(ask(TPOST, tc_zero, ts_own, tmp_own, q))
            r['res']['text own state, no caption KV'] = L_(ask(TPOST, tc_po, None, tmp_own, q)); r['res']['text other state, no caption KV'] = L_(ask(TPOST, tc_px, None, tmp_oth, q))
            rows.append(json.dumps(dict(r, kind='q')))
        hh = lambda kv: [(k_.half().cpu(), v_.half().cpu()) for k_, v_ in kv]
        STATES = dict(scap_own={i: SC[0][i].float().cpu() for i in SC[0]}, scap_oth={i: SC[1][i].float().cpu() for i in SC[1]}, stxt_own={i: st_own[i][0].float() for i in LIN},
                      stxt_oth={i: st_oth[i][0].float() for i in LIN}, svis={i: vst[i][0].float() for i in LIN})
        torch.save(STATES, f'{OD}/{v}_states.pt')
        torch.save(dict(video=v, other=OTHER[v], mp=mp, chunks=nC, fork_own=hh(fkv_own), fork_own_pos=fpos_own, fork_oth=hh(fkv_oth), fork_oth_pos=fpos_oth,
                        text_own=hh(tkv_own), text_oth=hh(tkv_oth), text_own_pos=tpos_own.cpu(), text_oth_pos=tpos_oth.cpu(), n_store=[ns_own, ns_oth], text_last_pos=[tmp_own, tmp_oth]), f'{OD}/{v}_mem.pt')
        for l in rows: fo.write(l + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', other_video=OTHER[v], chunks=nC, caption_kv=[int(tkv_own[0][0].shape[2]), int(tkv_oth[0][0].shape[2])], check=chk,
                                 sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_text=round(t3 - t2, 1), sec_q=round(time.time() - t3, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'build %.0fs stream %.0fs text %.0fs q %.0fs' % (t1 - t0, t2 - t1, t3 - t2, time.time() - t3), flush=True)
    del S, FK, FP, SC, tc_own, tc_oth, tc_swap, tc_zero, tc_po, tc_px; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)

