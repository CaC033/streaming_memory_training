"""Offline mechanism check (uses annotated evidence times; NOT a streaming method): is the caption-KV shortfall a storage problem
(evidence captions are cut into fragments) or a read problem (caption KV appended to the visual pass cannot override the visual answer)?
Same text stream as ms-56 (lvb_textstream.py: window WT=2048 text tokens of whole captions, evicted caption tokens ranked by later-use,
store ST=2048 tokens). Every evicted caption keeps its full KV on CPU, so each question can build its own store at the same budget:
  A  visual + store                                   (baseline, recomputed for pairing)
  B  + caption KV, token fragments                    (ms-56 read 1: global top-ST later-use tokens; must reproduce ms-56)
  C  + caption KV, evidence captions whole            (evicted evidence captions kept whole, rest of ST filled with top later-use fragments)
  D  + caption KV, random non-evidence captions whole (same number of whole captions from non-evidence evicted chunks, rest filled the same way)
  E  + evidence caption text before the question      (same evidence captions as C, as text in the visual pass, ms-56 retrieval format)
Evidence chunks: 16 s chunks overlapping [a, b]. If evicted evidence exceeds ST tokens, the evidence captions with the highest summed
later-use are kept whole until ST is reached (flagged ev_truncated). Window chunks are whole in every condition.
Pre-registered (video bootstrap, 1114 q; confident-wrong = baseline wrong with margin >= 0.3 in this run's A):
  storage bottleneck if  C - B >= +0.02 (CI > 0) and C - D >= +0.02 (CI > 0) and C fixes >= 15 confident-wrong questions;
  read-format bottleneck if C - B < +0.01 and E - C >= +0.02 (CI > 0);
  otherwise mixed / undecided.  Sanity: B agrees with ms-56 'own caption KV' argmax on >= 0.97 of questions, and per video
  caption_kv_read equals ms-56 caption_kv_read[0] with frag_store == 2048.
Margin = probability of the top option minus the second (softmax over the 4 option log-probs of condition A).
Primary analysis: all 1114 q. Secondary (pre-registered): questions with n_ev_whole > 0; questions with ev_truncated reported separately;
questions whose evidence is only in the window have C = D = B by construction."""
import os, sys, json, time, math, random
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('--out'); _ap.add_argument('--videos', default=''); _a, _ = _ap.parse_known_args()
OUT, VIDS = _a.out, _a.videos
SMOKE = int(os.environ.get('SMOKE', '0'))
if SMOKE: OUT = OUT.replace('.jsonl', '_smoke.jsonl')
sys.argv = ['x', '--out', OUT, f'--videos={VIDS}']      # equals form: video ids may start with '-'
exec(open('lvb_textstream.py').read().split('def L(x)')[0])       # model, helpers, ask, cat, prune, keep_recent, etc. (args.wt=2048, args.st=2048)
def L(x): return x.cpu().numpy().round(4).tolist()
def text_stream_full(C, mp):
    """lvb_textstream.text_stream for own captions, but keeps every evicted caption whole: returns window KV with chunk ids, and
    evicted = {chunk: (later-use per token, [(K, V) per FULL layer] on CPU, fp16)}"""
    ids0 = torch.tensor(proc.tokenizer.encode(TPRE, add_special_tokens=False), device=DEV); TOK = cap_tokens(C, None)
    base = max(0, mp - len(ids0) - sum(len(t) for t in TOK))
    p0 = (base + torch.arange(len(ids0), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids0[None]), position_ids=p0, use_cache=True).past_key_values
    P = len(ids0); pos = base + P; win = []; use = {}; evicted = {}; ntok = 0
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
            kept = {x for x, _ in keep}
            for kk, nn_ in win:
                if kk in kept: continue
                o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                evicted[kk] = (u.float().cpu(), [(cache.layers[li].keys[0, :, o0:o1].half().cpu(), cache.layers[li].values[0, :, o0:o1].half().cpu()) for li in FULL])
            apply_keep(cache, win, keep, P); win = keep
    win_kv = [(cache.layers[li].keys[:, :, P:].clone(), cache.layers[li].values[:, :, P:].clone()) for li in FULL]
    return win_kv, [kk for kk, _ in win], evicted, ntok
def build_store(evicted, whole):
    """store of ST tokens: chunks in `whole` kept entirely, the remaining budget filled with the top later-use tokens of the other
    evicted chunks (same rule as ms-56); time order preserved. Returns KV list (GPU, bf16) and n tokens."""
    whole = [k for k in sorted(whole) if k in evicted]
    nw = sum(len(evicted[k][0]) for k in whole); rest = max(0, args.st - nw)
    others = [k for k in sorted(evicted) if k not in set(whole)]
    sc = torch.cat([evicted[k][0] for k in others]) if others else torch.zeros(0)
    mask_all = torch.zeros(len(sc), dtype=torch.bool)
    if rest > 0 and len(sc): mask_all[sc.topk(min(rest, len(sc))).indices] = True
    parts = []; o = 0; om = {}
    for k in others: om[k] = mask_all[o:o + len(evicted[k][0])]; o += len(evicted[k][0])
    for k in sorted(evicted):
        if k in set(whole): parts.append([(K, V) for K, V in evicted[k][1]])
        elif om.get(k) is not None and om[k].any(): m = om[k]; parts.append([(K[:, m], V[:, m]) for K, V in evicted[k][1]])
    if not parts: return None, 0
    mem = [(torch.cat([p_[j][0] for p_ in parts], 1)[None].to(DEV, torch.bfloat16), torch.cat([p_[j][1] for p_ in parts], 1)[None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    return mem, int(mem[0][0].shape[2])
def ev_chunks(C, a, b):
    return [k for k, (s, e) in enumerate(C['chunk_times']) if e > a and s <= b] or [min(range(len(C['chunk_times'])), key=lambda k: abs(C['chunk_times'][k][0] - a))]
for v in vids:
    if v in done: continue
    torch.manual_seed(0); t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json'))
    assert len(C['captions']) == rec['chunks']
    with torch.no_grad():
        vc = restore_cache(rec['cache']); s = rec['grp']; Cn = min(args.read, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1).to(DEV)
        vmem = [(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        win_kv, win_ids, evicted, ntok = text_stream_full(C, rec['mp']); t1 = time.time()
        frag, n_frag = build_store(evicted, [])
        sc_all = torch.cat([evicted[k][0] for k in sorted(evicted)]); m_all = torch.zeros(len(sc_all), dtype=torch.bool)
        m_all[sc_all.topk(min(args.st, len(sc_all))).indices] = True; frag_kept = {}; o = 0
        for k in sorted(evicted): frag_kept[k] = int(m_all[o:o + len(evicted[k][0])].sum()); o += len(evicted[k][0])
        m_frag = cat(cat(frag, win_kv), vmem)
        texts = [f"From {mmss(a)} to {mmss(b)}: {c_.strip()}" for (a, b), c_ in zip(C['chunk_times'], C['captions'])]
        rows = []; qs = rec['questions'][:2] if SMOKE else rec['questions']
        for x in qs:
            q = x['question']; ev = ev_chunks(C, x.get('a', 0), x.get('b', 0)); ev_out = [k for k in ev if k in evicted]
            ev_out = sorted(ev_out, key=lambda k: -float(evicted[k][0].sum())); keep_ev = []; nt = 0
            for k in ev_out:
                if nt + len(evicted[k][0]) > args.st: continue
                keep_ev.append(k); nt += len(evicted[k][0])
            rng = random.Random(int(x['uid'])); pool = [k for k in evicted if k not in set(ev)]; rng.shuffle(pool); rnd = []; nr = 0
            for k in pool:                      # token-matched to the whole evidence captions, capped at ST
                if nr >= nt: break
                if nr + len(evicted[k][0]) > args.st: continue
                rnd.append(k); nr += len(evicted[k][0])
            mC, nC = build_store(evicted, keep_ev); mD, nD = build_store(evicted, rnd)
            ev_text = [texts[k] for k in sorted(set(keep_ev) | {k for k in ev if k in set(win_ids)})]
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x.get('a'), b=x.get('b'), qtype=x.get('qtype'), duration=x.get('duration'),
                     n_ev=len(ev), n_ev_evicted=len(ev_out), n_ev_whole=len(keep_ev), ev_truncated=len(keep_ev) < len(ev_out), ev_tokens=nt, rnd_tokens=nr,
                     store_tokens=dict(frag=n_frag, ev=nC, rnd=nD), n_rnd_whole=len(rnd), ev_whole_ids=sorted(keep_ev), rnd_ids=sorted(rnd),
                     ev_in_frag=sum(frag_kept.get(k, 0) for k in ev_out), ev_in_window=[k for k in ev if k in set(win_ids)], res={})
            r['res']['visual + store'] = L(ask(rec['post'], vc, vmem, rec['mp'], q))
            r['res']['caption KV, token fragments'] = L(ask(rec['post'], vc, m_frag, rec['mp'], q))
            r['res']['caption KV, evidence captions whole'] = L(ask(rec['post'], vc, cat(cat(mC, win_kv), vmem), rec['mp'], q))
            r['res']['caption KV, random non-evidence captions whole'] = L(ask(rec['post'], vc, cat(cat(mD, win_kv), vmem), rec['mp'], q))
            q_ev = 'Notes written while watching earlier parts of the video:\n' + '\n'.join(ev_text) + '\n' + q
            r['res']['evidence caption text before the question'] = L(ask(rec['post'], vc, vmem, rec['mp'], q_ev))
            rows.append(json.dumps(dict(r, kind='q')))
            del mC, mD
        for l in rows: fo.write(l + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', caption_tokens=ntok, n_evicted=len(evicted), window_chunks=len(win_ids), frag_store=n_frag,
                                 caption_kv_read=n_frag + int(win_kv[0][0].shape[2]), sec_text=round(t1 - t0, 1), sec_q=round(time.time() - t1, 1),
                                 cpu_kv_GB=round(sum(len(e[0]) for e in evicted.values()) * 32e3 / 1e9, 2), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'text %.0fs q %.0fs' % (t1 - t0, time.time() - t1), flush=True)
    del vc, vmem, win_kv, evicted, frag, m_frag, rec; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if SMOKE: break
print('ALL_DONE', flush=True)
