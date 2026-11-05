"""Text-memory pilot, stage B: storage budget replay, Step 4 in-inference training, and LVBench QA with Qwen3.5-9B reading the notes (text only).
Hypotheses (stated before running):
 H1 text memory: notes kept within 8k text tokens answer LVBench at least as well as our bounded KV store (stored later-use 5%, ~9k visual tokens + 4K window, 0.494);
    falsified if the best 8k text condition <= 0.494 (paired over videos).
 H2 Step 4: retention driven by the online-trained head beats the same head without updates by >= 0.02; falsified if the gain < 0.02 or its CI includes 0.
Memory conditions per video (all notes rendered '[mm:ss-mm:ss] text' in time order):
 all descriptions (no management, no budget) | managed memory, no budget (final live items after ADD/MERGE/SUPERSEDE/NOOP) |
 for each budget B: descriptions only + coverage eviction; managed + {least recently updated, random, coverage, similarity EMA (untrained),
 Step 4 head frozen at init, Step 4 head trained online} eviction."""
import os, sys, json, time, math, copy, argparse, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=16)
ap.add_argument('--budgets', default='8192,2048'); ap.add_argument('--videos', default=''); ap.add_argument('--out', default='textmem/qa')
ap.add_argument('--opsdir', default='textmem/ops'); ap.add_argument('--capdir', default='textmem/cap'); ap.add_argument('--check', action='store_true')
ap.add_argument('--lr', type=float, default=0.05)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc import proc, model, lm, LET, LETTERS, DEV        # memc patches Gated DeltaNet to continue state across multi-token chunks
tok = proc.tokenizer
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
dur_ = {v: byv[v][0]['duration'] for v in byv}; vs_ = sorted(dur_, key=lambda v: -dur_[v]); load_ = [0.0] * args.nparts; asg_ = [[] for _ in range(args.nparts)]
for v_ in vs_:
    j_ = int(np.argmin(load_)); asg_[j_].append(v_); load_[j_] += dur_[v_]
vids = asg_[args.part] if not args.videos else args.videos.split(',')
os.makedirs(args.out, exist_ok=True); fo_name = f'{args.out}/p{args.part}.jsonl'
done = set(json.loads(l)['uid'] for l in open(fo_name)) if os.path.exists(fo_name) else set()
fo = open(fo_name, 'a'); fd = open(f'{args.out}/step4_p{args.part}.jsonl', 'a')
BUD = [int(b) for b in args.budgets.replace(':', ',').split(',')]
def mmss(t): t = int(t); return f'{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}' if t >= 3600 else f'{t // 60:02d}:{t % 60:02d}'
def line(it): return f"[{mmss(it['t0'])}-{mmss(it['t1'])}] {it['text']}"
def ntok(it): return len(tok.encode(line(it) + '\n', add_special_tokens=False))
# ------------------------------------------------------------------ Step 4 head (< 35k parameters)
D, R1, R2, NF = 1024, 16, 8, 16
class Head(nn.Module):
    def __init__(s, seed=0):
        super().__init__(); g = torch.Generator().manual_seed(seed)
        s.A = nn.Parameter(torch.randn(R1, D, generator=g) / D ** .5)       # low-rank similarity
        s.wf = nn.Parameter(torch.zeros(NF)); s.bb = nn.Parameter(torch.tensor(-7.0))   # BCE logit = score + bb
        s.U = nn.Parameter(torch.zeros(D, R2)); s.V = nn.Parameter(torch.randn(D, R2, generator=g) / D ** .5)
        s.alpha = nn.Parameter(torch.tensor(0.5))
    def score(s, x, Em, Fm):            # x (B,D)  Em (B,n,D)  Fm (B,n,NF) -> (B,n)
        return 10.0 * torch.einsum('br,bnr->bn', F.normalize(x @ s.A.T, dim=-1), F.normalize(Em @ s.A.T, dim=-1)) + Fm @ s.wf
    def forward(s, x, Em, Fm, mask):
        sc = s.score(x, Em, Fm).masked_fill(~mask, -1e4)
        h = torch.einsum('bn,bnd->bd', sc.softmax(-1), Em)
        pred = F.normalize(x + s.alpha * h + (h @ s.V) @ s.U.T, dim=-1)
        return sc, pred
EMB = torch.zeros(20000, D, device=DEV); NE = [0]
def feats(it, x, step, dur):
    f = np.zeros(NF, np.float32)
    f[0] = math.log1p(step - it['created']) / 5; f[1] = math.log1p(step - it['touched_i']) / 5; f[2] = math.log1p(it['n_merge'])
    f[3] = math.log1p(it['hits']); f[4] = math.log1p(it['ntok']) / 5; f[5] = it['t0'] / dur; f[6] = (it['t1'] - it['t0']) / 600
    f[7] = float(it.get('sup', False)); f[8] = float(it['emb'] @ x); return f
def replay(evs, obs, dur, B, policy, seed=0, diag=None):
    """Re-run the logged memory events under a storage budget B (text tokens) with an eviction policy. Returns the final live items."""
    rng = random.Random(seed); items = {}; nid = 0; mp = {}; NE[0] = 0        # mp: logged item id -> replay item id
    head = opt = None
    if policy.startswith('step4'):
        head = Head(seed).to(DEV); opt = torch.optim.SGD(head.parameters(), lr=args.lr) if policy == 'step4 trained' else None
        res = []; nseen = 0; prev = None; stats = dict(cos=[], cos_copy=[], bce_logit=[], bce_y=[], cos_frozen0=[])
    def live(): return [k for k, it in items.items() if it['alive']]
    def batch(tuples):
        n = max(len(t[1]) for t in tuples); Bn = len(tuples)
        X = torch.stack([t[0] for t in tuples]); Em = torch.zeros(Bn, n, D, device=DEV); Fm = torch.zeros(Bn, n, NF, device=DEV)
        M = torch.zeros(Bn, n, dtype=torch.bool, device=DEV); Y = torch.zeros(Bn, n, device=DEV); Xn = torch.stack([t[4] for t in tuples])
        for b, (x, ei, fm, y, xn) in enumerate(tuples):
            k = len(ei); Em[b, :k] = EMB[ei]; Fm[b, :k] = fm; M[b, :k] = True; Y[b, :k] = y
        return X, Em, Fm, M, Y, Xn
    for st, ev in enumerate(evs):
        x = obs[st]; xt = torch.from_numpy(x.astype(np.float32)).to(DEV)
        L = live(); tgt = mp.get(ev['target']) if ev.get('target') is not None else None
        if tgt is not None and not items[tgt]['alive']: tgt = None
        # ---- Step 4: the new window is the self-supervised target for the prediction made at the previous window
        if head is not None and prev is not None:
            px, pei, pfm, pkeys = prev
            y = torch.tensor([1.0 if (k == tgt and ev['op'] in ('MERGE', 'SUPERSEDE')) else 0.0 for k in pkeys], device=DEV)
            tup = (px, pei, pfm, y, xt)
            with torch.no_grad():
                X, Em, Fm, M, Y, Xn = batch([tup]); sc, pred = head(X, Em, Fm, M)
                stats['cos'].append(float((pred * Xn).sum())); stats['cos_copy'].append(float((X * Xn).sum()))
                stats['bce_logit'] += (sc[0, :len(pkeys)] + head.bb).tolist(); stats['bce_y'] += y.tolist()
            if opt is not None:
                bt = [tup] + (rng.sample(res, min(128, len(res))) if res else [])
                X, Em, Fm, M, Y, Xn = batch(bt); sc, pred = head(X, Em, Fm, M)
                lcos = (1 - (pred * Xn).sum(-1)).mean()
                lbce = F.binary_cross_entropy_with_logits((sc + head.bb)[M], Y[M], pos_weight=torch.tensor(10.0, device=DEV))
                opt.zero_grad(); (lcos + lbce).backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
                nseen += 1
                if len(res) < 512: res.append(tup)
                else:
                    j = rng.randrange(nseen)
                    if j < 512: res[j] = tup
        # ---- apply the logged operation (if its target was evicted, the observation is added as a new item instead)
        op = ev['op']; o = dict(t0=ev['t0'], t1=ev['t1'])
        def new_item(text, emb, sup=False):
            nonlocal nid
            k = nid; nid += 1
            items[k] = dict(text=text, emb=emb, t0=o['t0'], t1=o['t1'], alive=True, created=st, touched_i=st, n_merge=0, hits=0, sup=sup, r=None)
            items[k]['ntok'] = ntok(items[k]); return k
        if op == 'MERGE' and tgt is not None:
            it = items[tgt]; it['text'] = ev['merged']; it['emb'] = embtab_np[ev['_eidx']]; it['t1'] = max(it['t1'], o['t1'])
            it['touched_i'] = st; it['n_merge'] += 1; it['hits'] += 1; it['ntok'] = ntok(it); cur = tgt
        elif op == 'SUPERSEDE' and tgt is not None:
            items[tgt]['alive'] = False; cur = new_item(ev['obs'], x.astype(np.float32), True); mp[ev['new']] = cur
        elif op == 'NOOP':
            cur = None
        else:   # ADD, or MERGE / SUPERSEDE whose target is gone
            cur = new_item(ev['obs'], x.astype(np.float32)); 
            if ev.get('new') is not None and op == 'ADD': mp[ev['new']] = cur
            if op == 'SUPERSEDE' and ev.get('new') is not None: mp[ev['new']] = cur
        if op == 'MERGE' and tgt is None and ev.get('target') is not None: mp[ev['target']] = cur
        # ---- retention scores
        L = live()
        if policy == 'similarity EMA':
            for k in L:
                s_ = float(items[k]['emb'] @ x); items[k]['r'] = s_ if items[k]['r'] is None else 0.9 * items[k]['r'] + 0.1 * s_
        if head is not None:
            for k in L:
                if items[k].get('eid_text') != items[k]['text']:
                    EMB[NE[0]] = torch.from_numpy(np.asarray(items[k]['emb'], np.float32)).to(DEV); items[k]['eid'] = NE[0]; NE[0] += 1; items[k]['eid_text'] = items[k]['text']
            eids = torch.tensor([items[k]['eid'] for k in L], device=DEV)
            fm = torch.from_numpy(np.stack([feats(items[k], x, st, dur) for k in L])).to(DEV)
            with torch.no_grad():
                X, Em, Fm, M, Y, Xn = batch([(xt, eids, fm, torch.zeros(len(L), device=DEV), xt)])
                sc, _ = head(X, Em, Fm, M); pr = torch.sigmoid(sc[0] + head.bb).tolist()
            pr = [0.0 if p != p else p for p in pr]
            for k, p in zip(L, pr): items[k]['r'] = p if items[k]['r'] is None else 0.9 * items[k]['r'] + 0.1 * p
        # ---- evict until within budget (never the item just written)
        while B and sum(items[k]['ntok'] for k in live()) > B:
            Lc = [k for k in live() if k != cur]
            if not Lc: break
            if policy == 'least recently updated': k = min(Lc, key=lambda k: (items[k]['touched_i'], k))
            elif policy == 'random': k = rng.choice(Lc)
            elif policy == 'coverage':
                srt = sorted(live(), key=lambda k: items[k]['t0']); gap = {}
                for j, k2 in enumerate(srt):
                    a = items[srt[j - 1]]['t1'] if j > 0 else 0.0; b = items[srt[j + 1]]['t0'] if j + 1 < len(srt) else ev['t1']
                    gap[k2] = b - a
                k = min(Lc, key=lambda k: (gap[k], k))
            else: k = min(Lc, key=lambda k: (items[k]['r'] if items[k]['r'] is not None else 1.0, k))
            items[k]['alive'] = False
        if head is not None:
            keep = [j for j, k in enumerate(L) if items[k]['alive']]
            if keep:
                kj = torch.tensor(keep, device=DEV); prev = (xt, eids[kj], fm[kj], [L[j] for j in keep])
    if head is not None and diag is not None:
        yl = np.array(stats['bce_y']); lg = np.array(stats['bce_logit'])
        auc = None
        if yl.sum() > 0 and (1 - yl).sum() > 0:
            from scipy.stats import rankdata
            rk = rankdata(lg); auc = float((rk[yl == 1].sum() - yl.sum() * (yl.sum() + 1) / 2) / (yl.sum() * (1 - yl).sum()))
        diag.update(dict(cos_pred_next=float(np.mean(stats['cos'])) if stats['cos'] else None, cos_copy_next=float(np.mean(stats['cos_copy'])) if stats['cos_copy'] else None,
                         reuse_auc=auc, n_pos=int(yl.sum()), n=int(len(yl))))
    return sorted([items[k] for k in live()], key=lambda it: (it['t0'], it['t1']))
# ------------------------------------------------------------------ QA scoring with a shared notes prefix
INSTR = "\nAnswer with the option's letter from the given choices directly."
def prefix(items, dur):
    body = f'The following are time-stamped notes written while watching a long video ({mmss(dur)} long), in time order.\n' + '\n'.join(line(it) for it in items)
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': body + '@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); ids = tok.encode(pre, add_special_tokens=False); cache = None
    with torch.no_grad():
        for i in range(0, len(ids), 8192):
            cache = lm(input_ids=torch.tensor(ids[i:i + 8192], device=DEV)[None], past_key_values=cache, use_cache=True).past_key_values
    return cache, post, len(ids)
def ask(cache, post, q):
    sid = tok.encode('\n' + q + INSTR + post, add_special_tokens=False); c = copy.deepcopy(cache)
    with torch.no_grad():
        h = lm(input_ids=torch.tensor(sid, device=DEV)[None], past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        lg = model.lm_head(h)[0].float()
    del c
    return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS])[:4].log_softmax(0).cpu().numpy().round(4).tolist()
def oneshot(items, dur, q):   # check: same input in a single forward
    body = f'The following are time-stamped notes written while watching a long video ({mmss(dur)} long), in time order.\n' + '\n'.join(line(it) for it in items)
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': body + '@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); ids = tok.encode(pre, add_special_tokens=False) + tok.encode('\n' + q + INSTR + post, add_special_tokens=False)
    with torch.no_grad(): lg = model.lm_head(lm(input_ids=torch.tensor(ids, device=DEV)[None]).last_hidden_state[:, -1])[0].float()
    return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS])[:4].log_softmax(0).cpu().numpy().round(4).tolist()
POL = ['least recently updated', 'random', 'coverage', 'similarity EMA', 'step4 frozen', 'step4 trained']
for v in vids:
    todo = [x for x in byv[v] if x['uid'] not in done]
    if not todo: continue
    t0 = time.time(); dur = todo[0]['duration']
    evs = [json.loads(l) for l in open(f'{args.opsdir}/{v}.jsonl')]; fin = evs[-1]; evs = evs[:-1]; assert fin.get('END') == 'END'
    z = np.load(f'{args.opsdir}/{v}.npz'); obs = z['obs'].astype(np.float32); embtab_np = np.zeros((len(evs), D), np.float32)
    for e_i, e in zip(z['ev_idx'], z['emb']): embtab_np[e_i] = e
    for j, e in enumerate(evs): e['_eidx'] = j
    caps = [json.loads(l) for l in open(f'{args.capdir}/{v}.jsonl')][:-1]
    allde = [dict(t0=r['t0'], t1=r['t1'], text=(r['content'] + ' ' + r['logic']).strip()) for r in caps if not r['skip'] and (r['content'] or r['logic'])]
    for it in allde: it['ntok'] = ntok(it)
    conds = {'all descriptions, no budget': allde,
             'managed memory, no budget': sorted([dict(t0=it['t0'], t1=it['t1'], text=it['text']) for it in fin['items'].values() if it['alive']], key=lambda it: (it['t0'], it['t1']))}
    diags = {}
    for B in BUD:
        # descriptions only (no operations), coverage eviction: replay with every observation as ADD
        evA = [dict(ev, op='ADD', target=None) for ev in evs]
        conds[f'descriptions only, coverage eviction, {B}'] = replay(evA, obs, dur, B, 'coverage')
        for pol in POL:
            dg = {}
            conds[f'managed, {pol}, {B}'] = replay(evs, obs, dur, B, pol, diag=dg)
            if dg: diags[f'{pol}, {B}'] = dg
    trep = time.time() - t0
    fd.write(json.dumps(dict(video=v, diag=diags, ntok={c: sum(ntok(it) for it in its) for c, its in conds.items()}, nitems={c: len(its) for c, its in conds.items()}, sec_replay=round(trep, 1))) + '\n'); fd.flush()
    rows = {x['uid']: dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=dur, qtype=x['qtype'], res={}, ntok={}) for x in todo}
    for c, its in conds.items():
        cache, post, n = prefix(its, dur)
        for x in todo:
            rows[x['uid']]['res'][c] = ask(cache, post, x['question']); rows[x['uid']]['ntok'][c] = n
        if c == f'managed, coverage, {BUD[-1]}':
            for x in todo: rows[x['uid']]['res'][f'(check) single forward, managed, coverage, {BUD[-1]}'] = oneshot(its, dur, x['question'])
        if args.check and c.startswith('managed, coverage'):
            a1 = ask(cache, post, todo[0]['question']); a2 = oneshot(its, dur, todo[0]['question'])
            print('CHECK repeat', rows[todo[0]['uid']]['res'][c], a1, 'oneshot', a2, flush=True)
        del cache; torch.cuda.empty_cache()
    for x in todo: fo.write(json.dumps(rows[x['uid']]) + '\n')
    fo.flush(); print(v, len(todo), f'replay {trep:.0f}s total {time.time() - t0:.0f}s', {c: len(i) for c, i in list(conds.items())[:3]}, flush=True)
print('ALL_DONE', flush=True)

