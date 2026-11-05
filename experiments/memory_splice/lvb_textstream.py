"""Separate text stream for self-captions (no insertion into the visual stream).
Hypothesis: captions kept in their own text-only stream (own DeltaNet state + bounded caption KV), read at answer time next to the visual
stream, add video-specific accuracy on top of the visual detail store.
Visual side reuses results/ucache (4K window + carried state; grouped real representatives + count, top 4096 read as copies) = baseline.
Text stream per video: a text-only context ('Notes written while watching a long video, in time order:'), captions 'From mm:ss to mm:ss: ...'
(results/lvb_cap) forwarded one by one; full-attention window of WT text tokens (whole captions); evicted caption tokens ranked by later-use
(attention from the next captions' queries while in the window), store pruned to ST tokens. Text-stream DeltaNet state carried.
Read 1: caption KV (text window + text store) appended as extra KV in the visual stream's answer pass (full-attention layers only).
Read 2: the question is also answered inside the text stream (its own DeltaNet state + caption KV); answer log-probs are added to the
visual log-probs (product of experts) and renormalised.
Controls: the same with other-video captions (next video in sorted order with at least as many chunks, own timestamps, cut to own token length).
Reference: retrieved captions (TF-IDF top 12) as text before the question in the visual pass.
Pre-registered: content own - other >= +0.02 and net own - baseline >= +0.02 (each read), video bootstrap on 1114 q."""
import os, sys, json, time, math, copy, argparse, re, collections
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--wt', type=int, default=2048); ap.add_argument('--st', type=int, default=2048)
ap.add_argument('--read', type=int, default=4096)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
UC = 'results/ucache'; E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
ALLV = sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')})
NCAP = {v: len(json.load(open(f'results/lvb_cap/{v}.json'))['captions']) if os.path.exists(f'results/lvb_cap/{v}.json') else -1 for v in ALLV}
def other_of(v):
    i = ALLV.index(v)
    for j in range(1, len(ALLV)):
        u = ALLV[(i + j) % len(ALLV)]
        if NCAP[u] >= NCAP[v]: return u
    return ALLV[(i + 1) % len(ALLV)]
OTHER = {v: other_of(v) for v in ALLV}
vids = args.videos.split(':') if args.videos else ALLV
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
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
    """per chunk: timestamp prefix + body; the other-video body is cut or extended (cycling its following captions) to exactly the own length"""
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
def text_stream(C, Cother=None, mp=None):
    """returns text cache (window only, DeltaNet state carried), caption store KV (list per FULL layer), max position, n tokens written"""
    ids0 = torch.tensor(proc.tokenizer.encode(TPRE, add_special_tokens=False), device=DEV); TOK = cap_tokens(C, Cother)
    base = 0 if mp is None else max(0, mp - len(ids0) - sum(len(t) for t in TOK))   # captions end right before the visual question position
    p0 = (base + torch.arange(len(ids0), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids0[None]), position_ids=p0, use_cache=True).past_key_values; P = len(ids0); pos = base + P; win = []; use = {}; store = []; ntok = 0
    for k in range(len(TOK)):
        ids = torch.tensor(TOK[k], device=DEV); n = len(ids); p = (pos + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        CAP['on'] = True; CAP['H'] = {}; cache = lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values; CAP['on'] = False; H = CAP['H']
        assert len(H) > 0
        pos += n; ntok += n; win.append((k, n)); off = P; pos_in = {}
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
                store.append((u.float().cpu(), [(cache.layers[li].keys[0, :, o0:o1].half().cpu(), cache.layers[li].values[0, :, o0:o1].half().cpu()) for li in FULL]))
                if sum(len(s[0]) for s in store) > 2 * args.st: store = prune(store)
            apply_keep(cache, win, keep, P); win = keep
    store = prune(store)
    mem = None if not store else [(torch.cat([s[1][j][0] for s in store], 1)[None].to(DEV, torch.bfloat16), torch.cat([s[1][j][1] for s in store], 1)[None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    win_kv = [(cache.layers[li].keys[:, :, P:].clone(), cache.layers[li].values[:, :, P:].clone()) for li in FULL]
    return cache, cat(mem, win_kv), mem, pos - 1, ntok
def prune(store):
    """keep the ST tokens with the highest later-use across all stored captions (token level), preserve time order"""
    if not store: return store
    sc = torch.cat([s[0] for s in store])
    if len(sc) <= args.st: return store
    keep = torch.zeros(len(sc), dtype=torch.bool); keep[sc.topk(args.st).indices] = True; out = []; o = 0
    for u, kv in store:
        m = keep[o:o + len(u)]; o += len(u)
        if m.any(): out.append((u[m], [(K[:, m], V[:, m]) for K, V in kv]))
    return out
def tfidf_top(texts, q, k):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d in docs for w in d); qw = set(tok(q))
    sc = [sum((d[w] / max(1, sum(d.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d) for d in docs]
    return sorted(np.argsort(sc)[::-1][:k].tolist())
def L(x): return x.cpu().numpy().round(4).tolist()
for v in vids:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json')); Co = json.load(open(f'results/lvb_cap/{OTHER[v]}.json'))
    assert len(C['captions']) == rec['chunks']
    with torch.no_grad():
        vc = restore_cache(rec['cache']); s = rec['grp']; Cn = min(args.read, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1).to(DEV)
        vmem = [(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        tl0 = time.time(); tc_own, tkv_own, ts_own, tmp_own, nt_own = text_stream(C, None, rec['mp']); tc_oth, tkv_oth, ts_oth, tmp_oth, nt_oth = text_stream(C, Co, rec['mp']); t1 = time.time()
        m_own = cat(tkv_own, vmem); m_oth = cat(tkv_oth, vmem)
        texts = [f"From {mmss(a)} to {mmss(b)}: {c_.strip()}" for (a, b), c_ in zip(C['chunk_times'], C['captions'])]
        rows = []
        for x in rec['questions']:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x.get('a'), b=x.get('b'), qtype=x.get('qtype'), duration=x.get('duration'), res={})
            base = ask(rec['post'], vc, vmem, rec['mp'], q); r['res']['visual + store'] = L(base)
            r['res']['visual + store + own caption KV'] = L(ask(rec['post'], vc, m_own, rec['mp'], q))
            r['res']['visual + store + other-video caption KV'] = L(ask(rec['post'], vc, m_oth, rec['mp'], q))
            q_ret = 'Notes written while watching earlier parts of the video:\n' + '\n'.join(texts[i] for i in tfidf_top(texts, q, 12)) + '\n' + q
            r['res']['visual + store + retrieved caption text'] = L(ask(rec['post'], vc, vmem, rec['mp'], q_ret))
            to = ask(TPOST, tc_own, ts_own, tmp_own, q); tx = ask(TPOST, tc_oth, ts_oth, tmp_oth, q)   # text window is in the cache; its store is prepended
            r['res']['text stream alone, own'] = L(to); r['res']['text stream alone, other video'] = L(tx)
            r['res']['visual + store, fused with own text stream'] = L((base + to).log_softmax(0)); r['res']['visual + store, fused with other-video text stream'] = L((base + tx).log_softmax(0))
            rows.append(json.dumps(dict(r, kind='q')))
        for l in rows: fo.write(l + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', other_video=OTHER[v], caption_tokens=[nt_own, nt_oth], caption_kv_read=[int(tkv_own[0][0].shape[2]), int(tkv_oth[0][0].shape[2])], caption_store=[0 if ts_own is None else int(ts_own[0][0].shape[2]), 0 if ts_oth is None else int(ts_oth[0][0].shape[2])], text_last_pos=[tmp_own, tmp_oth], visual_mp=rec['mp'], sec_load=round(tl0 - t0, 1),
                                 visual_store_read=int(vmem[0][0].shape[2]), sec_text=round(t1 - t0, 1), sec_q=round(time.time() - t1, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'text %.0fs q %.0fs' % (t1 - t0, time.time() - t1), flush=True)
    del vc, vmem, tc_own, tc_oth, tkv_own, tkv_oth, ts_own, ts_oth, m_own, m_oth, rec; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)

