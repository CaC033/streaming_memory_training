"""Fork-encoded caption memory, step 2 (answering). Visual side = results/ucache (as ms-56: 4K window + carried state + grouped real
representatives with counts, top 4096 read as copies). Memories from step 1 (results/lvb_forkcap/<v>_mem.pt).
Arms (one run, paired): visual + store; + text-pass caption KV (own / other captions); + fork caption KV (own / other captions in own fork /
whole other video, positions re-rotated onto the own selected positions); visual + store 8192 (byte-matched to the caption KV);
+ retrieved caption text (reference). State arms on top of the own fork caption KV: lambda x layer set superposition of
(i) own caption state, (ii) other video's caption state, (iii) own text-pass state; (iv) whole other memory (other fork KV + other caption state);
(v) own caption state without de-meaning (0.25, all). De-meaning: per layer mean end state of the same type over videos of the other fold
(fold = index in sorted video list mod 2), so the mean never contains the evaluated video. lambda / layer set are chosen by cross-fitting in analysis."""
import os, sys, json, time, math, copy, argparse, re, collections
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--smoke', action='store_true')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as ROPE
UC = 'results/ucache'; FC = os.environ.get('FORKDIR', 'results/lvb_forkcap'); E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
ALLV = sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')}); FOLD = {v: i % 2 for i, v in enumerate(ALLV)}
LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
SETS = {'all': LIN, 'low': [i for i in LIN if i < 16], 'high': [i for i in LIN if i >= 16]}; LAMS = [0.25, 0.5, 1.0]
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
TEMPLATE = None
def restore_cache(st):
    global TEMPLATE
    if TEMPLATE is None:
        ids = torch.tensor(proc.tokenizer.encode('hello', add_special_tokens=False), device=DEV)[None]
        with torch.no_grad(): TEMPLATE = lm(input_ids=ids, use_cache=True).past_key_values
    c = copy.deepcopy(TEMPLATE)
    for i, L in enumerate(c.layers):
        a, b = st[i]
        if i in FULL: L.keys, L.values = a.to(DEV), b.to(DEV)
        else: L.recurrent_states, L.conv_states = a.to(DEV), b.to(DEV)
    return c
def ask(post, cache, mem, mp, q, add=None):
    """add: {layer: delta state (fp32, on DEV)} added to the recurrent state for this question only"""
    st = snapshot(cache)
    if add:
        for i, d in add.items(): L = cache.layers[i]; L.recurrent_states = (L.recurrent_states.float() + d).to(L.recurrent_states.dtype)
    n = set_mem(cache, mem) if mem is not None else 0
    lg = answer({'post': post}, cache, mp, q)[0][:4].log_softmax(0)
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); return lg
def cat(a, b):
    if a is None: return b
    if b is None: return a
    return [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(a, b)]
def gpu(kv): return [(k.to(DEV, torch.bfloat16), v.to(DEV, torch.bfloat16)) for k, v in kv]
def rerot(K, delta):
    """rotate cached (post-RoPE) keys by a per-token position delta: R(p+d) = R(d) R(p); text tokens use equal t/h/w positions"""
    pid = delta.to(DEV).view(1, 1, -1).expand(3, 1, -1)
    Kf = K.float(); cos, sin = lm.rotary_emb(Kf, pid); _, k2 = ROPE(Kf, Kf, cos.float(), sin.float()); return k2.to(K.dtype)
def even(n_src, n_tgt): return torch.linspace(0, max(n_src - 1, 0), n_tgt).round().long() if n_tgt > 0 else torch.zeros(0, dtype=torch.long)
def remap(kv_o, pos_o, ns_o, pos_t, ns_t):
    """other video's selected caption KV onto the own selected positions: store -> store, window -> window, evenly subsampled within each"""
    idx = torch.cat([even(ns_o, ns_t), ns_o + even(len(pos_o) - ns_o, len(pos_t) - ns_t)]); d = (pos_t - pos_o[idx]).long(); ii = idx.to(DEV)
    return [(rerot(k[:, :, ii], d), v[:, :, ii]) for k, v in kv_o]
def fix_pos(kv, pos, mp):
    """fork captions of the last chunk sit at positions > mp (the question's positions): shift that block to end at mp"""
    over = pos > mp
    if not over.any(): return kv, pos
    d = torch.zeros(len(pos), dtype=torch.long); d[over] = mp - int(pos[over].max()); new = pos + d
    return [(rerot(k, d), v) for k, v in kv], new
def to_pos(kv, pos, tgt): d = (tgt - pos).long(); return [(rerot(k, d), v) for k, v in kv]
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def tfidf_top(texts, q, k):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d in docs for w in d); qw = set(tok(q))
    sc = [sum((d[w] / max(1, sum(d.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d) for d in docs]
    return sorted(np.argsort(sc)[::-1][:k].tolist())
def L_(x): return x.cpu().numpy().round(4).tolist()
if args.selftest:   # RoPE re-rotation check: layer-3 keys depend on positions only through RoPE (layers 0-2 are DeltaNet)
    rec = torch.load(f'{UC}/{ALLV[0]}.pt', weights_only=False); vc = restore_cache(rec['cache']); mp = rec['mp']
    ids = torch.tensor(proc.tokenizer.encode('\nFrom 00:00 to 00:16: A man walks into a kitchen.', add_special_tokens=False), device=DEV); n = len(ids); out = {}
    with torch.no_grad():
        for p0 in [mp + 1, mp - 5000]:
            st = snapshot(vc); p = (p0 + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=vc, use_cache=True)
            out[p0] = vc.layers[FULL[0]].keys[:, :, -n:].clone(); restore(vc, st)
        k2 = rerot(out[mp + 1], torch.full((n,), -5001))
        err = (k2.float() - out[mp - 5000].float()).abs().max().item(); ref = out[mp - 5000].float().abs().max().item()
        print('SELFTEST rerot max abs err', err, 'ref max', ref, 'no-rotation err', (out[mp + 1].float() - out[mp - 5000].float()).abs().max().item(), flush=True)
    sys.exit(0)
# ---- fold means of end states
def load_states(v): return torch.load(f'{FC}/{v}_states.pt', weights_only=False, map_location='cpu')
SUM = {0: {}, 1: {}}; CNT = {0: 0, 1: 0}
for v in ALLV:
    if not os.path.exists(f'{FC}/{v}_states.pt'): continue
    s = load_states(v); f = FOLD[v]; CNT[f] += 1
    for typ in ['scap_own', 'stxt_own']:
        for i in LIN: SUM[f].setdefault(typ, {}).setdefault(i, 0); SUM[f][typ][i] = SUM[f][typ][i] + s[typ][i].float()
if not args.smoke: assert CNT[0] == 38 and CNT[1] == 38, CNT
print('fold counts', CNT, flush=True)
def fold_mean(f, typ, excl=None):
    """mean end state of fold f (never the evaluated video's fold); excl: also leave this video out"""
    if CNT[f] == 0: f = 1 - f   # smoke only
    out = {}
    for i in LIN:
        sm, n = SUM[f][typ][i], CNT[f]
        if excl is not None and FOLD[excl] == f and os.path.exists(f'{FC}/{excl}_states.pt'): sm = sm - load_states(excl)[typ][i].float(); n -= 1
        out[i] = sm / max(n, 1)
    return out
vids = args.videos.split(':') if args.videos else ALLV
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
for v in vids:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); M = torch.load(f'{FC}/{v}_mem.pt', weights_only=False); u = M['other']
    Mo = torch.load(f'{FC}/{u}_mem.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json'))
    assert M['mp'] == rec['mp'], (M['mp'], rec['mp'])
    SV = load_states(v); SO = load_states(u)
    svis_diff = max(float((SV['svis'][i] - rec['cache'][i][0].float()).abs().max()) for i in LIN)   # step-1 stream vs ucache stream
    mu = {'scap_own': fold_mean(1 - FOLD[v], 'scap_own'), 'stxt_own': fold_mean(1 - FOLD[v], 'stxt_own')}; mu_x = {'scap_own': fold_mean(1 - FOLD[v], 'scap_own', excl=u)}
    def dstate(S, typ, lam, layers, demean=True, m=None):
        m = m or mu
        return {i: lam * (S[i].float() - (m[typ][i] if demean else 0)).to(DEV) for i in layers}
    with torch.no_grad():
        vc = restore_cache(rec['cache']); s = rec['grp']
        def vstore(n):
            n = min(n, len(s['score'])); cnt = s['count'][:n].clamp(min=1).to(DEV)
            return [(s['K'][j][:, :n].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16), s['V'][j][:, :n].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        vmem = vstore(4096); vmem8 = vstore(8192)
        mp = rec['mp']; T_own = gpu(M['text_own']); T_oth = gpu(M['text_oth'])
        F_own, pos_own = fix_pos(gpu(M['fork_own']), M['fork_own_pos'], mp); F_oth, _ = fix_pos(gpu(M['fork_oth']), M['fork_oth_pos'], mp)
        F_txtpos = to_pos(gpu(M['fork_own']), M['fork_own_pos'], M['text_own_pos'])
        F_whole = remap(gpu(Mo['fork_own']), Mo['fork_own_pos'], Mo['n_store'][0], pos_own, M['n_store'][0])
        m_T = cat(T_own, vmem); m_To = cat(T_oth, vmem); m_F = cat(F_own, vmem); m_Fo = cat(F_oth, vmem); m_Fw = cat(F_whole, vmem); m_Ft = cat(F_txtpos, vmem)
        n_over = int((M['fork_own_pos'] > mp).sum())
        texts = [f"From {mmss(a)} to {mmss(b)}: {c_.strip()}" for (a, b), c_ in zip(C['chunk_times'], C['captions'])]
        ADD = {}
        for lam in LAMS:
            for sn, layers in SETS.items():
                ADD[f'own caption state {lam} {sn}'] = (m_F, dstate(SV['scap_own'], 'scap_own', lam, layers))
                ADD[f'other-video caption state {lam} {sn}'] = (m_F, dstate(SO['scap_own'], 'scap_own', lam, layers, m=mu_x))
                ADD[f'own text-pass state {lam} {sn}'] = (m_F, dstate(SV['stxt_own'], 'stxt_own', lam, layers))
                ADD[f'whole other memory: other fork KV + other caption state {lam} {sn}'] = (m_Fw, dstate(SO['scap_own'], 'scap_own', lam, layers, m=mu_x))
        ADD['own caption state 0.25 all, not de-meaned'] = (m_F, dstate(SV['scap_own'], 'scap_own', 0.25, LIN, demean=False))
        rows = []; t1 = time.time()
        for x in rec['questions']:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x.get('qtype'), res={})
            P = rec['post']
            r['res']['visual + store'] = L_(ask(P, vc, vmem, mp, q))
            r['res']['+ text-pass caption KV'] = L_(ask(P, vc, m_T, mp, q)); r['res']['+ text-pass caption KV, other captions'] = L_(ask(P, vc, m_To, mp, q))
            r['res']['+ fork caption KV'] = L_(ask(P, vc, m_F, mp, q)); r['res']['+ fork caption KV, other captions in own fork'] = L_(ask(P, vc, m_Fo, mp, q))
            r['res']['+ fork caption KV, whole other video'] = L_(ask(P, vc, m_Fw, mp, q))
            r['res']['+ fork caption KV at text-pass positions'] = L_(ask(P, vc, m_Ft, mp, q))
            r['res']['visual + store 8192'] = L_(ask(P, vc, vmem8, mp, q))
            q_ret = 'Notes written while watching earlier parts of the video:\n' + '\n'.join(texts[i] for i in tfidf_top(texts, q, 12)) + '\n' + q
            r['res']['+ retrieved caption text'] = L_(ask(P, vc, vmem, mp, q_ret))
            for name, (mem, add) in ADD.items(): r['res']['+ fork caption KV + ' + name] = L_(ask(P, vc, mem, mp, q, add))
            rows.append(json.dumps(dict(r, kind='q')))
        for l in rows: fo.write(l + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', other_video=u, fold=FOLD[v], caption_kv=int(F_own[0][0].shape[2]), store_read=[int(vmem[0][0].shape[2]), int(vmem8[0][0].shape[2])], svis_vs_ucache_maxdiff=svis_diff, n_fork_tokens_after_mp=n_over,
                                 sec_load=round(t1 - t0, 1), sec_q=round(time.time() - t1, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'load %.0fs q %.0fs' % (t1 - t0, time.time() - t1), flush=True)
    del vc, vmem, vmem8, T_own, T_oth, F_own, F_oth, F_whole, F_txtpos, m_T, m_To, m_F, m_Fo, m_Fw, m_Ft, ADD, rec, M, Mo, SV, SO; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)

