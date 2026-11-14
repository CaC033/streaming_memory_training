"""ovo-117 single-segment QA readability (no training, no video stream, no detail store, no other segments).
Offline read path of ovo-104 (m104h.py): the prompt prefix pq is run once -> c0 (full-attention KV + DeltaNet state of the prefix). Each evidence
segment j (WeMM-Embedding-2B 30-s vector -> projector -> 8 soft tokens) is written as <|vision_start|> + 8 soft + <|vision_end|> from the prefix
state (each write sees only the prefix), positions QMP+1+10j .. QMP+10+10j; only the 10 KV entries of the 6 full-attention layers are kept
(DeltaNet state back to the prefix state = KV-only read). The question then reads prefix + the n segments' KV (time order), positions from
QMP+10n+1. No segment ('none' = question only) reads the prefix alone from QMP+1 (as m104h ce_none).
Prompts / letter scores: validation = m106lib.qa_read (m111t / m116v validation reads, LET5 letters A-E); LVBench = m90lib.qpass with
m38lib.suffix + lscore (m111e). Plain reads pass an empty bias dict (attention = m90lib.attn90, no section-specific handling; bitwise the same as
m104h's zero bias). P3g = ovo-111 gated read: zero bias over the segment entries -> m111g gated attention (path 1 = prefix only, path 2 =
separate softmax over the segments x gate g of val_step150).
Projectors: P1 = results/r104/warm/final.pt; P2 = results/r107/train_qw/val_step200.pt; P3 = results/r111/train/val_step150.pt (its key/value
LoRA active only in its writes). All eval mode.
Evidence: LVBench = 30-s segments of results/r101/r83v/v/<video>.npz whose span overlaps [ev_a, ev_b] (a108 rule: start <= ev_b and end > ev_a;
none -> nearest centre); validation = ev_segs of the question in its target stream (data/vmt/streams_val2.json, one copy per id as an115/an116).
More than --maxseg segments -> --maxseg taken evenly (np.linspace, rounded). Other video: LVBench = the next video in data/qsel51.json (as m111e),
validation = the stream partner (as m111t); segment slot t <- partner segment floor(t * n_partner / n_own) (same relative position, same count).
Every read in all cyclic option orders (mcq(x, k), k = 0..n-1). Batched: writes of a question's own + other segments in one forward; ungated
reads of all orders x (own, other) in one forward (right padded; the letter score is taken at each row's own last token); P3g reads one by one.
--mode smoke: (1) ovo-104 description cross-entropy on the first --nce validation segments of m104h (own / other / none) vs val_final.npz;
(2) LVBench question-only read at the stream-end position (results/r99/lvb314 'mp') vs results/r116/lvb 'qonly'; (3) batched vs one-by-one
reads (every projector, every order) on a few questions of each set."""
import os, sys, json, time, argparse, random, contextlib
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='run'); ap.add_argument('--set', default='lvb'); ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--out', default='results/r117'); ap.add_argument('--maxseg', type=int, default=8); ap.add_argument('--nce', type=int, default=64)
ap.add_argument('--projs', default='P1'); ap.add_argument('--sets', default='lvb,val'); ap.add_argument('--smoke_n', type=int, default=5); ap.add_argument('--batched', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]; PJ = args.projs.split(',')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
from m106lib import qa_read, prompt_ids
import m90lib as _m9, m110lora as LZ
LZ.install(lm, FULL, 16, 16.0)
import m111g as MG
GPU = torch.cuda.get_device_name(0); OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
rnd = lambda t: [round(float(a), 4) for a in t]
# ---------------- projectors
CKP = {'P1': 'results/r104/warm/final.pt', 'P2': 'results/r107/train_qw/val_step200.pt', 'P3': 'results/r111/train/val_step150.pt'}
PROJ = {}
for nm, pth in CKP.items():
    ck = torch.load(f'{B}/{pth}', map_location='cpu', weights_only=False); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; gsd = {k: ck.pop(k) for k in list(ck) if k.startswith('gate.')}
    p_ = Proj100(float(ck.pop('VIS_RMS'))).to(DEV); p_.load_state_dict({k: v.float() for k, v in ck.items()}); p_.eval(); PROJ[nm] = p_
    if nm == 'P3': NL3 = LZ.load(lsd); NG3 = MG.gate_load(gsd)
print('LoRA tensors', NL3, 'gate loaded', NG3, 'gate absmax', float(MG.GATE['g'].abs().max()), 'len(pq)', len(pq), 'QMP', QMP, flush=True)
# ---------------- prefix state
with torch.no_grad():
    c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    TB = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KV0 = {li: (c0.layers[li].keys.detach().clone(), c0.layers[li].values.detach().clone()) for li in FULL}; ST0 = lin_states(c0); N0 = {li: KV0[li][0].shape[2] for li in FULL}
def reset(c): set_kv(c, {li: KV0[li] for li in FULL}); set_lin(c, ST0)
reset(c0)
def ex(t, n): return t.expand(n, *t.shape[1:]).contiguous()
def setB(n, E=None):
    """batched prefix state in TB: KV = prefix (expanded) [+ per-row segment KV E[li] (n, NKV, m, d)], DeltaNet state = prefix state."""
    set_kv(TB, {li: (ex(KV0[li][0], n), ex(KV0[li][1], n)) if E is None else (torch.cat([ex(KV0[li][0], n), E[li][0]], 2), torch.cat([ex(KV0[li][1], n), E[li][1]], 2)) for li in FULL})
    set_lin(TB, {i: (ex(r, n), ex(cv, n)) for i, (r, cv) in ST0.items()})
@torch.no_grad()
def write1(soft, j, lora):
    """one segment (8, D) written from the prefix state at slot j -> {li: (1, NKV, 10, d)} (m104h seg_kv for j = 0)."""
    reset(c0); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (QMP + 1 + GWS * j + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with (LZ.on() if lora else contextlib.nullcontext()): lm(inputs_embeds=e, position_ids=p, past_key_values=c0, use_cache=True)
    E = {li: (c0.layers[li].keys[:, :, N0[li]:].clone(), c0.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}; reset(c0); return E
@torch.no_grad()
def writeB(soft, slots, lora):
    """soft (n, 8, D), slots (n,) -> {li: (n, NKV, 10, d)}; every row written from the prefix state, batched."""
    n = soft.shape[0]; setB(n); e = torch.cat([EV[:1][None].expand(n, -1, -1), soft, EV[1:][None].expand(n, -1, -1)], 1)
    p = (QMP + 1 + GWS * torch.as_tensor(slots, device=DEV)[:, None] + torch.arange(GWS, device=DEV)[None]).view(1, n, GWS).expand(3, n, GWS)
    with (LZ.on() if lora else contextlib.nullcontext()): lm(inputs_embeds=e, position_ids=p, past_key_values=TB, use_cache=True)
    return {li: (TB.layers[li].keys[:, :, N0[li]:].clone(), TB.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
def seq_of(K, idx):
    """per-segment KV rows idx of {li: (N, NKV, 10, d)} -> section {li: (1, NKV, 10 len(idx), d)} in the given order."""
    return {li: tuple(T[idx].permute(1, 0, 2, 3).reshape(1, T.shape[1], GWS * len(idx), T.shape[-1]) for T in K[li]) for li in FULL}
def zero_bias(E): return {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL}
# ---------------- prompts and scores
def mcq(x, k=0): n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
def rot_lvb(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
def ids_of(S_, x, k): return prompt_ids(mcq(x, k))[0] if S_ == 'val' else suffix(rot_lvb(x, k), post_q).tolist()
def score_row(S_, h_row, n):
    if S_ == 'val': g = model.lm_head(h_row[None]).float()[0]; return torch.stack([torch.logsumexp(g[LET5[i]], -1) for i in range(n)])
    return lscore(h_row)
def read1(S_, x, k, mp, E=None, BZ=None):
    """one read with the reference functions (validation: m106lib.qa_read; LVBench: m90lib.qpass + lscore) from c0."""
    reset(c0)
    if S_ == 'val': return rnd(qa_read(c0, mp, mcq(x, k), E, BZ)[1]) if E is not None else rnd(qa_read(c0, mp, mcq(x, k))[1])
    sid = suffix(rot_lvb(x, k), post_q)
    return rnd(qpass(c0, mp, sid, E, BZ, lens=False, scorer=lscore)[0]) if E is not None else rnd(qpass(c0, mp, sid, lens=False, scorer=lscore)[0])
@torch.no_grad()
def readB(S_, idl, n, mp, E=None):
    """batched plain reads: idl = list of token-id lists (right padded), E = per-row segment KV {li: (b, NKV, m, d)} or None."""
    b = len(idl); L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0
    try:
        p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}
    return [rnd(score_row(S_, H[i, len(t) - 1], n)) for i, t in enumerate(idl)]
# ---------------- questions
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; TL = f'{B}/results/r101/r83v/v'
def evsel(ix):
    ix = list(ix); return (ix if len(ix) <= args.maxseg else [ix[int(round(u))] for u in np.linspace(0, len(ix) - 1, args.maxseg)]), len(ix)
def lvb_items(v):
    z = np.load(f'{TL}/{v}.npz'); sp = np.array(z['tiles'], float); W = z['tile'].astype(np.float32); u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    out = []
    for i in sorted(i for i in QALL if QALL[i]['video_rel'] == v):
        x = QALL[i]; ea, eb = float(x['ev_a']), float(x['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
        if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
        ix, ntot = evsel([int(h) for h in hit]); io = [min(int(t * len(Wu) / len(W)), len(Wu) - 1) for t in ix]
        out.append(dict(set='lvb', id=i, video=v, other=u, task=x['task'], gt=x['gt'], n_opt=4, x=x, segs=ix, segs_other=io, n_ev=ntot, Wo=W[ix], Wx=Wu[io], nT=len(W)))
    return out
VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return np.concatenate([tiles(pc) for pc in s['pieces']])
def val_items():
    seen = {}
    for t in PK:
        for q in BYV[t]['qs']:
            if q['fmt'] != 'mc': continue
            if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (t, q)
    out = []
    for i in sorted(seen):
        t, q = seen[i]; s = BYV[t]; W = W_of(s); Wp = W_of(BYV[s['partner']]); nT = len(W); assert nT == s['nT'], (t, nT, s['nT'])
        ix, ntot = evsel(sorted(set(int(e) for e in q['ev_segs']))); io = [min(int(u * len(Wp) / nT), len(Wp) - 1) for u in ix]
        out.append(dict(set='val', id=i, video=t, other=s['partner'], stem=q.get('stem', t), task=QF[i]['type'], gt=QF[i]['gt'], n_opt=len(QF[i]['options']), x=QF[i], segs=ix, segs_other=io, n_ev=ntot, Wo=W[ix], Wx=Wp[io], nT=nT, is_target=q.get('is_target', 1)))
    return out
# ---------------- one question, all reads
@torch.no_grad()
def run_q(it, batched=True):
    S_ = it['set']; x = it['x']; n = it['n_opt']; ns = len(it['segs']); mpS = QMP + GWS * ns; LG = {}; idl = [ids_of(S_, x, k) for k in range(n)]
    if batched: sc = readB(S_, idl, n, QMP)
    else: sc = [read1(S_, x, k, QMP) for k in range(n)]
    for k in range(n): LG[f'none@o{k}'] = sc[k]
    Wo, Wx = torch.from_numpy(it['Wo']).to(DEV), torch.from_numpy(it['Wx']).to(DEV)
    for nm in PJ:
        so, sx = PROJ[nm](Wo), PROJ[nm](Wx); lora = nm == 'P3'
        if batched: K = writeB(torch.cat([so, sx]), list(range(ns)) * 2, lora); Eo, Ex = seq_of(K, list(range(ns))), seq_of(K, list(range(ns, 2 * ns)))
        else:
            Ko = [write1(so[j], j, lora) for j in range(ns)]; Kx = [write1(sx[j], j, lora) for j in range(ns)]
            Eo = {li: tuple(torch.cat([e[li][w] for e in Ko], 2) for w in (0, 1)) for li in FULL}; Ex = {li: tuple(torch.cat([e[li][w] for e in Kx], 2) for w in (0, 1)) for li in FULL}
        if batched:
            EB = {li: (torch.cat([ex(Eo[li][0], n), ex(Ex[li][0], n)]), torch.cat([ex(Eo[li][1], n), ex(Ex[li][1], n)])) for li in FULL}
            sc = readB(S_, idl + idl, n, mpS, EB)
        else: sc = [read1(S_, x, k, mpS, Eo, {}) for k in range(n)] + [read1(S_, x, k, mpS, Ex, {}) for k in range(n)]
        for k in range(n): LG[f'{nm}:own@o{k}'] = sc[k]; LG[f'{nm}:other@o{k}'] = sc[n + k]
        if nm == 'P3':
            for k in range(n): LG[f'P3g:own@o{k}'] = read1(S_, x, k, mpS, Eo, zero_bias(Eo)); LG[f'P3g:other@o{k}'] = read1(S_, x, k, mpS, Ex, zero_bias(Ex))
    return LG
def row_of(it, LG): return dict(kind='q', **{k: (int(it[k]) if isinstance(it[k], (np.integer,)) else it[k]) for k in ('set', 'id', 'video', 'other', 'task', 'gt', 'n_opt', 'segs', 'segs_other', 'n_ev', 'nT')}, stem=it.get('stem', it['video']), is_target=it.get('is_target', 1), lg=LG)
# ---------------- in-job checks (first job only: --smoke_n > 0)
CH = dict(gpu=GPU, projs=PJ, batched=args.batched, pq_last_tokens=proc.tokenizer.decode(pq[-3:].tolist())); t0 = time.time()
if args.smoke_n > 0 and 'P1' in PJ:
    # (1) ovo-104 description cross-entropy on m104h's validation segments (items('val'), random.Random(0).shuffle, first 400; other = next item of another stream)
    ST_ = [o for o in load_streams() if os.path.exists(f"{TD4}/{o['stream']}.npz")]; VA = []
    for o in ST_:
        if o['split'] != 'val': continue
        z = np.load(f"{TD4}/{o['stream']}.npz"); W = z['tile'].astype(np.float32)
        for t in range(len(W)):
            tg = target_ids(o, [t])
            if len(tg) > 8: VA.append((o['stream'], t, W[t], tg))
    random.Random(0).shuffle(VA); VA = VA[:400]; zf = np.load(f'{B}/results/r104/warm/val_final.npz')
    CH['ce_order_same'] = all(VA[j][0] == str(zf['sid'][j]) and VA[j][1] == int(zf['t'][j]) for j in range(len(VA)))
    P1 = PROJ['P1']; res = {'own': [], 'oth': [], 'non': []}
    with torch.no_grad():
        for j in range(args.nce):
            s, t, w, tg = VA[j]; k = (j + 1) % len(VA)
            while VA[k][0] == s: k = (k + 1) % len(VA)
            so = P1(torch.from_numpy(w)[None].to(DEV))[0]; sx = P1(torch.from_numpy(VA[k][2])[None].to(DEV))[0]
            reset(c0); res['own'].append(float(desc_ce(c0, QMP + GWS, tg, write1(so, 0, False), {})))
            reset(c0); res['oth'].append(float(desc_ce(c0, QMP + GWS, tg, write1(sx, 0, False), {})))
            reset(c0); res['non'].append(float(desc_ce(c0, QMP, tg)))
    CH['ce'] = {k: dict(n=args.nce, mean_now=round(float(np.mean(v)), 5), mean_r104=round(float(zf[k][:args.nce].mean()), 5), maxabs=float(np.abs(np.array(v) - zf[k][:args.nce]).max()),
                        bitwise=int(sum(a == float(b) for a, b in zip(v, zf[k][:args.nce])))) for k, v in res.items()}
    print('CHECK1', json.dumps(CH['ce']), CH['ce_order_same'], flush=True)
    # (2) LVBench question-only read at the stream-end position (results/r99/lvb314 mp) vs results/r116/lvb qonly, all 314
    agree = tot = 0; md = 0.0; same_bits = 0; Ps = set()
    for v in VALL:
        vv = [r for r in map(json.loads, open(f'{B}/results/r99/lvb314/{v}.jsonl')) if r['kind'] != 'q'][0]; mp_ = vv['info']['mp']; Ps.add(vv['info']['P'])
        for r in map(json.loads, open(f'{B}/results/r116/lvb/{v}.jsonl')):
            if r['kind'] != 'q': continue
            sc = read1('lvb', QALL[r['id']], 0, mp_); sref = r['lg']['qonly']; tot += 1; agree += int(np.argmax(sc) == np.argmax(sref)); md = max(md, max(abs(a - b) for a, b in zip(sc, sref))); same_bits += int(sc == sref)
    CH['qonly_streampos'] = dict(n=tot, same_choice=agree, bitwise=same_bits, maxdiff=md, stream_prefix_P=sorted(Ps), len_pq=len(pq)); print('CHECK2', json.dumps(CH['qonly_streampos']), flush=True)
    (Pst,) = sorted(Ps)
    with torch.no_grad(): cP = lm(input_ids=pq[None, :Pst], position_ids=torch.arange(Pst, device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    agree = tot = 0; md = 0.0; same_bits = 0
    for v in VALL:
        vv = [r for r in map(json.loads, open(f'{B}/results/r99/lvb314/{v}.jsonl')) if r['kind'] != 'q'][0]; mp_ = vv['info']['mp']
        for r in map(json.loads, open(f'{B}/results/r116/lvb/{v}.jsonl')):
            if r['kind'] != 'q': continue
            sc = rnd(qpass(cP, mp_, suffix(QALL[r['id']], post_q), lens=False, scorer=lscore)[0]); sref = r['lg']['qonly']; tot += 1; agree += int(np.argmax(sc) == np.argmax(sref)); md = max(md, max(abs(a - b) for a, b in zip(sc, sref))); same_bits += int(sc == sref)
    CH['qonly_streampos_streamprefix'] = dict(n=tot, same_choice=agree, bitwise=same_bits, maxdiff=md, prefix_tokens=Pst); print('CHECK2b', json.dumps(CH['qonly_streampos_streamprefix']), flush=True)
if args.smoke_n > 0:
    # (3) batched vs one by one, every projector of this job, every order
    IT = lvb_items(VALL[0])[:args.smoke_n] + val_items()[:args.smoke_n]; mx = 0.0; flips = 0; nr = 0; tb = ts = 0.0
    for it in IT:
        t1 = time.time(); a = run_q(it, True); tb += time.time() - t1; t1 = time.time(); b = run_q(it, False); ts += time.time() - t1
        for k in a: nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(a[k], b[k]))); flips += int(np.argmax(a[k]) != np.argmax(b[k]))
    CH['batch_vs_single'] = dict(questions=len(IT), reads=nr, choice_differs=flips, max_letter_diff=mx, sec_batched=round(tb, 1), sec_single=round(ts, 1)); print('CHECK3', json.dumps(CH['batch_vs_single']), flush=True)
CH['sec'] = round(time.time() - t0, 1); TAG = '_'.join(PJ) + ('B' if args.batched else ''); json.dump(CH, open(f'{OUT}/checks_{TAG}.json', 'w'), indent=1)
# ---------------- run
for S_ in args.sets.split(','):
    items = [it for v in VALL for it in lvb_items(v)] if S_ == 'lvb' else val_items()
    items = items[args.part::args.nparts]; fo_ = f'{OUT}/{TAG}_{S_}_part{args.part}.jsonl'
    done = {json.loads(l)['id'] for l in open(fo_)} if os.path.exists(fo_) else set(); t0 = time.time(); nq = 0; nreads = 0; torch.cuda.reset_peak_memory_stats()
    print('set', S_, 'items', len(items), 'done', len(done), 'gpu', GPU, flush=True)
    with open(fo_, 'a') as fo:
        for it in items:
            if it['id'] in done: continue
            LG = run_q(it, bool(args.batched)); fo.write(json.dumps(row_of(it, LG)) + '\n'); fo.flush(); nq += 1; nreads += len(LG)
            if nq % 50 == 0: print('Q', S_, nq, round(time.time() - t0, 1), flush=True)
    el = time.time() - t0
    meta = dict(set=S_, projs=PJ, part=args.part, gpu=GPU, questions=nq, reads=nreads, sec=round(el, 1), q_per_sec=round(nq / max(el, 1e-9), 3), reads_per_sec=round(nreads / max(el, 1e-9), 1),
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 2), truncated=sum(int(it['n_ev'] > args.maxseg) for it in items), maxseg=args.maxseg)
    json.dump(meta, open(f'{OUT}/meta_{TAG}_{S_}.json', 'w')); print('DONE_SET', json.dumps(meta), flush=True)
print('ALL_DONE', flush=True)
