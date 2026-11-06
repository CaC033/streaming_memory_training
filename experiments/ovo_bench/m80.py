"""ovo-80: encode-window sweep on NExT-QA (test MC, 8,564 q / 1,000 videos).
Whole video kept (2 fps, 1-s chunks, 98-112 visual tokens, timestamps k+0.25 s, 48-chunk block prefill, patched DeltaNet from memc).
Only during encoding, full-attention layers get a window mask: each token sees the prefix + the last W chunks (current included).
Conditions: unl (explicit causal mask, SDPA), w30, w9, flash (unl on the original flash path = numeric noise floor),
shuf (seconds shuffled, timestamps in order, unl), shuf9 (shuffled, W=9), qonly (question text only).
Reads: question suffix over all keys, original flash path, 5 letter scores. Output: one json line per video (resumable)."""
import os, sys, json, math, time, argparse
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice'
sys.path.insert(0, MS)
from memc import *            # model, proc, lm, LT, FULL, VTOK, LET, DEV, fwd, build_gpu, maxpos
import numpy as np, torch
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; ND = MS + '/data/nextqa/NExTVideo'
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']; L5 = 'ABCDE'; BLOCK = 48
TXT0 = 'The following is a video stream, shown in time order.'
INSTR = "\nAnswer with the option's letter from the given choices directly."
def dims(w, h, lo=98, hi=112):
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{L5[i]}. {o}' for i, o in enumerate(x['opts']))
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v
# ---------------- window-mask attention for full-attention layers (encoding only)
MK = dict(on=False, W=None, cid=None, masks={}, calls=0, check=None, S=None)
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def manual_check(q, k, v, scale, nc, nk, out):
    """independent window from spans: queries of the last chunk in this block; keys allowed = prefix + chunks >= k-W+1 (causal)."""
    S = MK['S']; W = MK['W']; sp = S['spans']; P = S['P']
    kl = max(j for j, (a, b) in enumerate(sp) if b <= nk); a, b = sp[kl]; dev = q.device
    qi = torch.arange(a, b, device=dev); rep = q.shape[1] // k.shape[1]
    kk = k.repeat_interleave(rep, 1)[0].float(); vv = v.repeat_interleave(rep, 1)[0].float()
    s = (q[0][:, qi - nc].float() @ kk.transpose(1, 2)) * scale
    j = torch.arange(nk, device=dev)[None]; causal = j <= qi[:, None]
    lo = sp[max(0, kl - W + 1)][0] if W is not None else 0
    win = causal & ((j < P) | (j >= lo))
    pc = torch.softmax(s.masked_fill(~causal[None], float('-inf')), -1)
    outside = float((pc * (~win).float()[None]).sum(-1).mean())
    o = torch.softmax(s.masked_fill(~win[None], float('-inf')), -1) @ vv
    ref = out[0][qi - nc].float().transpose(0, 1)
    return dict(relerr=float((o - ref).norm() / ref.norm()), outside_mass_causal=outside, chunk=kl, nk=nk)
def attn80(module, query, key, value, attention_mask, **kw):
    if not (MK['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device
    m = MK['masks'].get((nc, nk))
    if m is None:
        cid = MK['cid'][:nk]; ci = cid[nc:][:, None]; cj = cid[None, :]
        ok = torch.arange(nk, device=dev)[None, :] <= torch.arange(nc, nk, device=dev)[:, None]
        if MK['W'] is not None: ok = ok & ((cj < 0) | (ci - cj < MK['W']))
        m = torch.zeros(nq, nk, dtype=query.dtype, device=dev).masked_fill(~ok, float('-inf'))[None, None]
        MK['masks'] = {(nc, nk): m}
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); MK['calls'] += 1
    out = _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
    ck = MK['check']
    if ck is not None and module.layer_idx == ck['layer'] and nk > MK['S']['P']:
        ck.setdefault('blocks', []).append(manual_check(query, key, value, sc_, nc, nk, out[0] if isinstance(out, tuple) else out))
    return out
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn80
# ---------------- input building (as m38lib.build_inp, NExT-QA videos)
def decode(x):
    W_, H_ = dims(x['w'], x['h']); vr = VideoReader(f"{ND}/{x['video']}.mp4", ctx=dcpu(0), width=W_, height=H_)
    fps = vr.get_avg_fps(); n = len(vr); nC = max(1, int(math.floor(n / fps + 1e-6)))
    idx = [min(n - 1, int(round((k + d) * fps))) for k in range(nC) for d in (0.0, 0.5)]
    return np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0), nC
def mk_S(frames, nC):
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nC + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in range(nC)]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(frames[2 * k:2 * k + 2]) for k in range(nC)], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    S = build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC))
    N = S['spans'][-1][1]; assert N == len(S['ids']), (N, len(S['ids']))
    cid = torch.full((N,), -1, dtype=torch.long, device=DEV)
    for k, (a, b) in enumerate(S['spans']): cid[a:b] = k
    S['cid'] = cid; return S
@torch.no_grad()
def visb(S, ks):
    vo = model.model.get_video_features(S['pv'][S['offs'][ks[0]]:S['offs'][ks[-1] + 1]].to(DEV), S['grid'][ks[0]:ks[-1] + 1].to(DEV), return_dict=True)
    po = list(vo.pooler_output); assert len(po) == len(ks)
    for k, t in zip(ks, po): S['VC'][k] = t.to(torch.bfloat16)
@torch.no_grad()
def encode(S, W, sdpa=True, check=None):
    MK.update(on=sdpa, W=W, cid=S['cid'], masks={}, calls=0, check=check, S=S)
    try:
        cache = fwd(S, 0, S['P'], None); sp = S['spans']; n = len(sp); nb = 0
        for i in range(0, n, BLOCK):
            ks = list(range(i, min(i + BLOCK, n))); cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks); nb += 1
        if sdpa: assert MK['calls'] == len(FULL) * (1 + nb), (MK['calls'], nb)
        assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    finally: MK.update(on=False, masks={}, check=None, S=None)
    return cache, maxpos(S, n - 1)
@torch.no_grad()
def read(cache, mp, sid):
    st = lin_states(cache); orig = kv_of(cache)
    try:
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[0, -1]
        g = model.lm_head(h).float()
        return [float(torch.logsumexp(g[LET[L]], 0)) for L in L5]
    finally: set_kv(cache, orig); set_lin(cache, st)
def kvrel(ca, ref, sp):
    """per full layer: per-chunk mean over tokens of ||dK||/||K|| and ||dV||/||V|| (head-averaged), vs ref."""
    res = {}
    for li in FULL:
        o = []
        for X, Y in ((ca.layers[li].keys, ref[li][0]), (ca.layers[li].values, ref[li][1])):
            rel = ((X.float() - Y.float()).norm(dim=-1).mean(1)[0] / Y.float().norm(dim=-1).mean(1)[0].clamp_min(1e-6))
            o.append([round(float(rel[a:b].mean()), 6) for a, b in sp])
        res[li] = o
    return res
CONDS = [('unl', None, True, False), ('w30', 30, True, False), ('w9', 9, True, False), ('flash', None, False, False), ('shuf', None, True, True), ('shuf9', 9, True, True)]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--videos', default=''); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--outdir', default='results/r80')
    a = ap.parse_args(); os.makedirs(f'{a.outdir}/raw', exist_ok=True)
    V = json.load(open(f'{B}/results/r80/videos.json'))
    if a.videos: want = a.videos.split(','); V = [x for x in V if x['video'] in want]
    else: V = [x for i, x in enumerate(V) if i % a.nparts == a.part]
    fn = f'{a.outdir}/raw/{"smoke" if a.smoke else "part%02d" % a.part}.jsonl'
    done = set()
    if os.path.exists(fn):
        for l in open(fn):
            try: done.add(json.loads(l)['video'])
            except Exception: pass
    print('videos', len(V), 'done', len(done), 'gpu', torch.cuda.get_device_name(0), flush=True)
    content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
    qpre, qpost = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split('@@Q@@')
    with torch.no_grad():
        ids = torch.tensor(proc.tokenizer.encode(qpre, add_special_tokens=False), device=DEV)
        qcache = lm(input_ids=ids[None], position_ids=torch.arange(len(ids), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values; qmp = len(ids) - 1
    T0 = time.time()
    for x in V:
        if x['video'] in done: continue
        t0 = time.time(); fr, nC = decode(x); S = mk_S(fr, nC); del fr
        for i in range(0, nC, BLOCK): visb(S, list(range(i, min(i + BLOCK, nC))))
        sids = [torch.tensor(proc.tokenizer.encode('\n' + qtext(q) + INSTR + S['post'], add_special_tokens=False), device=DEV) for q in x['qs']]
        perm = np.random.default_rng(int(x['video']) % (2 ** 32) + 80).permutation(nC).tolist()
        rec = dict(video=x['video'], nC=nC, dur=x['dur'], ntok=int(S['spans'][-1][1]), keys=[q['key'] for q in x['qs']], sc={}, kv={}, chk={}, t={}, perm=perm)
        ref = None; sp = S['spans']
        for name, W, sd, sh in CONDS:
            t1 = time.time(); SS = S if not sh else {**S, 'VC': {k: S['VC'][perm[k]] for k in range(nC)}}
            ck = dict(layer=7) if (a.smoke and sd) else None
            cache, mp = encode(SS, W, sd, ck)
            rec['sc'][name] = [read(cache, mp, sid) for sid in sids]
            if ck is not None: rec['chk'][name + '_manual'] = ck
            if name == 'unl': ref = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}
            elif not sh:
                rec['kv'][name] = kvrel(cache, ref, sp)
                rec['chk'][name + '_L3_equal'] = bool(torch.equal(cache.layers[3].keys, ref[3][0]) and torch.equal(cache.layers[3].values, ref[3][1]))
                if W is not None:
                    e = sp[min(W, nC) - 1][1]
                    rec['chk'][name + '_L7_prewin_equal'] = bool(torch.equal(cache.layers[7].keys[:, :, :e], ref[7][0][:, :, :e]))
                    rec['chk'][name + '_L7_postwin_differs'] = (bool(not torch.equal(cache.layers[7].keys[:, :, e:], ref[7][0][:, :, e:])) if nC > W else None)
                    rec['chk'][name + '_all_equal'] = bool(all(torch.equal(cache.layers[li].keys, ref[li][0]) for li in FULL))
            del cache; rec['t'][name] = round(time.time() - t1, 2)
        rec['sc']['qonly'] = [read(qcache, qmp, torch.tensor(proc.tokenizer.encode('\n' + qtext(q) + INSTR + qpost, add_special_tokens=False), device=DEV)) for q in x['qs']]
        rec['t']['total'] = round(time.time() - t0, 2); rec['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        del S, ref; torch.cuda.empty_cache()
        with open(fn, 'a') as f: f.write(json.dumps(rec) + '\n')
        print(x['video'], 'nC', nC, 'ntok', rec['ntok'], 'nq', len(sids), 't', rec['t'], 'peak', rec['peak_gb'], 'elapsed', round(time.time() - T0), flush=True)
        if a.smoke: print('CHK', json.dumps(rec['chk']), flush=True)
    print('DONE', round(time.time() - T0), flush=True)
if __name__ == '__main__': main()

