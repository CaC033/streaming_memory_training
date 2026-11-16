"""ovo-132 (2026-11-16): does a learned question->segment matching find the evidence segment on LVBench when trained on far more (weak) queries?
Same probe as ovo-131 (m131p.py = m119p.py on the current write side: projector results/r125/B2/final.pt, K/V LoRA results/r126/L/final.pt;
m119.py patched by the same one-line replacement, keys written with kv_batched). New: training queries = Vript caption sentences of the
already-encoded Vript training streams (results/r125/segs.json without v0150, sentences results/r125/sents.json, >= 6 words), query prompt =
the ovo-129 sentence prompt '\\n' + INSTR_S + post_q followed by the sentence (feature = last sentence token). Candidates = a window of 51
consecutive unmerged 30-s segments of the sentence's stream that contains an owner segment (windows start at 0 or nT-51; random choice, seed
132); positives = owner segments of the sentence inside the window; segment at window index t written at slot t. 10% of Vript training source
videos (seed 132) are held out: their sentences (<= 3,000, seed 133) choose lr / weight decay / epoch (grids and epochs as m119p).
Training sizes --size N (first N of a fixed seed-132 permutation of the non-held sentences: nested); --vm 1 adds the 2,016 VideoMarathon
training questions of m119p (and their held-out questions to the selection set). Tests: Vript val (m129.vript_val(600, 24), the ovo-129 fv
draw, own window, positive = the sentence's segment), VideoMarathon val 209, LVBench merged 51 groups 293 (as m119p).
Scorers fitted: P1 (query-side full-rank map, keys frozen, 6 layers summed, group mean), P2 (both sides, mean keys), P3 (WeMM bilinear),
P0 (position only); untrained: P1 W = 0, WeMM cosine. Output results/r132/probe_<tag>.json."""
import os, sys, json, hashlib, argparse, types
ap0 = argparse.ArgumentParser(); ap0.add_argument('--size', type=int, default=2000); ap0.add_argument('--vm', type=int, default=0); ap0.add_argument('--smoke', type=int, default=0)
ap0.add_argument('--tag', default=''); ap0.add_argument('--nval', type=int, default=600); ap0.add_argument('--nsel', type=int, default=3000); ap0.add_argument('--bsq', type=int, default=32); ap0.add_argument('--p0', type=int, default=1)
A2 = ap0.parse_args(); TAG = A2.tag or (f'smoke{A2.smoke}' if A2.smoke else f"n{A2.size}{'_vm' if A2.vm else ''}")
HERE = os.path.dirname(os.path.abspath(__file__))
S119 = open(f'{HERE}/m119.py').read()
OLD = "PROJW = load_ck('results/r118/L/final.pt')"
NEW = ("PROJ['P1'] = load_proj100(f'{B}/results/r125/B2/final.pt').eval(); PROJW = load_ck('results/r126/L/final.pt'); "
       "print('WRITE_SIDE projector B2 scale', float(PROJW.scale), 'proj_maxdiff_vs_B2', float(max((a.detach().float() - b.detach().float()).abs().max() "
       "for a, b in zip(PROJW.parameters(), load_proj100(f'{B}/results/r125/B2/final.pt').parameters()))), flush=True)")
assert S119.count(OLD) == 1; S132 = S119.replace(OLD, NEW)
print('M132 m119.py md5', hashlib.md5(S119.encode()).hexdigest(), 'tag', TAG, json.dumps(vars(A2)), flush=True)
sys.argv = ['m119.py', '--mode', 'lib', '--out', 'results/r132']; __file__ = f'{HERE}/m119.py'
exec(compile(S132, f'{HERE}/m119.py', 'exec'), globals())
import collections
T0 = time.time(); GM = 51; OUT = dict(gpu=GPU, job=JOB, tag=TAG, args=vars(A2)); nL = len(FULL)
def el(): return time.time() - T0
# ---------------- streams: keys per group (51, 10, NKV, d) and WeMM group vectors (m119p verbatim)
SROW = {}; KSl = []; WGl = []; NG = []
def add_stream(name, W, G, KV):
    row = len(KSl); SROW[name] = row; ks = torch.zeros(nL, GM, GWS, NKV, DH, dtype=torch.bfloat16, device=DEV)
    for j, li in enumerate(FULL):
        K = KV[li] if all(len(g) == 1 for g in G) else None
        if K is None: E = sec_mean({l: KV_[0] for l, KV_ in KV_full.items()}, {l: KV_[1] for l, KV_ in KV_full.items()}, G)[0]; k = E[li][0][0].view(NKV, len(G), GWS, DH).permute(1, 2, 0, 3)
        else: k = K.view(NKV, len(G), GWS, DH).permute(1, 2, 0, 3)
        ks[j, :len(G)] = k
    wg = torch.zeros(GM, W.shape[1]); wg[:len(G)] = torch.stack([torch.from_numpy(W[g].astype(np.float32)).mean(0) for g in G]); KSl.append(ks); WGl.append(wg); NG.append(len(G)); return row
def kv_rows(KV): return {li: KV[li][0].permute(1, 0, 2, 3).reshape(NKV, -1, DH) for li in FULL}
# ---------------- Vript: training sentences and windows
INSTR_S = 'Describe one thing that happens in the video in one sentence.'; PS = proc.tokenizer.encode('\n' + INSTR_S + post_q, add_special_tokens=False); _TID = {}
def tid(s):
    if s not in _TID: _TID[s] = proc.tokenizer.encode(s, add_special_tokens=False)
    return _TID[s]
OUT['prompt_sentence'] = '\n' + INSTR_S + post_q + '<sentence>'; OUT['prompt_tokens'] = len(PS)
D = json.load(open(f'{B}/results/r125/segs.json')); SE = json.load(open(f'{B}/results/r125/sents.json')); EVS = np.zeros((len(SE), 2048), np.float32)
for p in (0, 1): EVS[p::2] = np.load(f'{B}/results/r125/wemm_text_part{p}of2.npy')
EVS /= np.linalg.norm(EVS, axis=1, keepdims=True); SEG = [x for x in D['segs'] if x['stream'] != 'v0150']; assert len(SEG) == 11568, len(SEG)
TWr = {}; OWNERS = collections.defaultdict(list)
for x in SEG:
    if x['stream'] not in TWr: TWr[x['stream']] = np.load(f"{B}/results/r104/tiles/{x['stream']}.npz")['tile'].astype(np.float32)
    for si in x['own']: OWNERS[si].append((x['stream'], int(x['t'])))
VSTR = json.load(open(f'{B}/data/vript/streams.json')); VAL_VIDS = {g['video'] for o in VSTR if o['split'] == 'val' for g in o['segs']}; TR_VIDS = sorted({x['video'] for x in SEG}); assert not (set(TR_VIDS) & VAL_VIDS)
HELDV = set(random.Random(132).sample(TR_VIDS, len(TR_VIDS) // 10)); rng = random.Random(132); VQ = []; nshort = 0
for si in sorted(OWNERS):
    s_ = SE[si]['s']
    if len(s_.split()) < 6: nshort += 1; continue
    byst = collections.defaultdict(list)
    for s, t in OWNERS[si]: byst[s].append(t)
    s = sorted(byst)[0] if len(byst) == 1 else rng.choice(sorted(byst)); ts = sorted(byst[s]); nT = len(TWr[s]); n = min(GM, nT)
    starts = sorted({0, nT - n}); a = rng.choice([a_ for a_ in starts if any(a_ <= t < a_ + n for t in ts)])
    VQ.append(dict(si=si, s=s, a=a, n=n, pos=[t - a for t in ts if a <= t < a + n], video=SE[si]['video'], nown=len(ts)))
FITP = [q for q in VQ if q['video'] not in HELDV]; SELP = [q for q in VQ if q['video'] in HELDV]; random.Random(132).shuffle(FITP); random.Random(133).shuffle(SELP)
VFIT = FITP[:(A2.smoke or A2.size)] if (A2.smoke or A2.size) else FITP; VSEL = SELP[:(min(A2.smoke, 200) if A2.smoke else A2.nsel)]
OUT['vript'] = dict(sentences_owned=len(OWNERS), short_dropped=nshort, usable=len(VQ), usable_fit_pool=len(FITP), usable_sel_pool=len(SELP), train_videos=len(TR_VIDS), held_videos=len(HELDV), fit=len(VFIT), sel=len(VSEL),
                    multi_owner=sum(q['nown'] > 1 for q in VQ), pos_per_q_mean=float(np.mean([len(q['pos']) for q in VQ])))
print('P VRIPT', json.dumps(OUT['vript']), round(el()), flush=True)
# ---------------- Vript val: m129.vript_val verbatim (ovo-129's fv draw with (600, 24)), also returning the sentence and its WeMM vector
AD = types.SimpleNamespace(seed9=129, nmin=5, nmax=51, margin=0.05, swap='near')
def near_swap(WA, VA_, r, e_, cj):
    sim = WA @ WA[r]; sim[VA_ == VA_[r]] = -2.0; order = np.argsort(-sim)
    for k, c in enumerate(order):
        ct = float(WA[c] @ e_)
        if ct < cj - AD.margin: return int(c), k, float(sim[c]), ct
    raise RuntimeError('no near swap')
def vript_val(nmax_items=200, tries_per_item=8):
    I = json.load(open(f'{B}/results/r124/items.json'))['items']; Et = np.load(f'{B}/results/r124/wemm_text.npz')['E'].astype(np.float32); Et /= np.linalg.norm(Et, axis=1, keepdims=True)
    ix = {s: i for i, s in enumerate(json.load(open(f'{B}/results/r124/wemm_text_sents.json')))}; TW = {}; rng = random.Random(AD.seed9); out = []; ntry = 0; order = list(range(len(I))); rng.shuffle(order)
    VP = []
    for o in json.load(open(f'{B}/data/vript/streams.json')):
        if o['split'] != 'val' or not os.path.exists(f"{B}/results/r104/tiles/{o['stream']}.npz"): continue
        TW[o['stream']] = np.load(f"{B}/results/r104/tiles/{o['stream']}.npz")['tile'].astype(np.float32)
        for t, (ta, tb) in enumerate(o['tiles']): VP.append((o['stream'], t, next(g for g in o['segs'] if g['k0'] <= ta < g['k1'])['video']))
    WAv = np.stack([TW[s][t] / np.linalg.norm(TW[s][t]) for s, t, v in VP]); vv_ = sorted({v for _, _, v in VP}); VAv = np.array([vv_.index(v) for _, _, v in VP]); ROWv = {(s, t): i for i, (s, t, v) in enumerate(VP)}
    for q in order:
        it = I[q]; s = it['stream']; t = int(it['t'])
        if s not in TW: TW[s] = np.load(f'{B}/results/r104/tiles/{s}.npz')['tile'].astype(np.float32)
        W = TW[s]; Wn = W / np.linalg.norm(W, axis=1, keepdims=True); nT = len(W); e_ = Et[ix[it['own']['sent']]]
        for _ in range(tries_per_item):
            ntry += 1; n = rng.randint(AD.nmin, AD.nmax); a = rng.randint(max(0, t - n + 1), min(t, nT - n)); c = Wn[a:a + n] @ e_; j = t - a; mg = float(c[j] - np.delete(c, j).max())
            if mg >= AD.margin:
                while True:
                    o2 = I[rng.randrange(len(I))]
                    if o2['video'] != it['video']: break
                if o2['stream'] not in TW: TW[o2['stream']] = np.load(f"{B}/results/r104/tiles/" + o2['stream'] + ".npz")['tile'].astype(np.float32)
                Wrand = TW[o2['stream']][int(o2['t'])][None]; cr, rk, vs, ct = near_swap(WAv, VAv, ROWv[(s, t)], e_, float(c[j])); s3, t3, v3 = VP[cr]; assert v3 != VP[ROWv[(s, t)]][2]
                tg = tid(it['own']['sent']); out.append(dict(W=W[a:a + n], j=j, n=n, tg=tg, margin=mg, stream=s, t=t, video=it['video'], e=e_.copy(), sent=it['own']['sent'])); break
        if len(out) >= nmax_items: break
    return out, dict(items=len(I), tried_items=order.index(q) + 1, draws=ntry, kept=len(out), streams=len({o['stream'] for o in out}), videos=len({o['video'] for o in out}), n_mean=float(np.mean([o['n'] for o in out])), pool_videos=len(vv_))
VV, vvinfo = vript_val(600, 24); VV = VV[:(min(A2.smoke, 60) if A2.smoke else A2.nval)]; OUT['vript_val'] = dict(vvinfo, used=len(VV)); assert not ({o['video'] for o in VV} & set(TR_VIDS))
print('P VVAL', json.dumps(OUT['vript_val']), round(el()), flush=True)
# ---------------- streams (rows of KS): Vript training windows (all 300, independent of --size), Vript val windows, VM val, LVBench; VM train if --vm
for s in sorted(TWr):
    nT = len(TWr[s]); n = min(GM, nT)
    for a in sorted({0, nT - n}): W = TWr[s][a:a + n]; add_stream(('vw', s, a), W, [[u] for u in range(n)], kv_rows(kv_batched(W, range(n))))
for q, S in enumerate(VV): add_stream(('vv', q), S['W'], [[u] for u in range(S['n'])], kv_rows(kv_batched(S['W'], range(S['n']))))
for t in sorted({it['video'] for it in VALI}):
    W = W_of(BYV[t]); KV_full = kv_batched(W, range(len(W))); add_stream(('val', t), W, [[u] for u in range(len(W))], {li: KV_full[li][0].permute(1, 0, 2, 3).reshape(NKV, -1, DH) for li in FULL})
LSP = {}
for v in VALL:
    z = np.load(f'{TL}/{v}.npz'); W = z['tile'].astype(np.float32); LSP[v] = (np.array(z['tiles'], float), {int(q): j for j, q in enumerate(z['qids'])}, z['tq'].astype(np.float32)); KV_full = kv_batched(W, range(len(W))); add_stream(('lvb', v), W, groups_for(len(W)), {li: None for li in FULL})
NBASE = len(KSl)     # rows used for the key normalisation of P2 (identical in every job)
if A2.vm:
    TS, SEC, items, info = train_data(); OUT['train_data'] = info; print('P DATA', json.dumps(info), round(el()), flush=True)
    for si in sorted(SEC):
        T = TS[si]['nT']; add_stream(('tr', si), W_of(TS[si]), [[t] for t in range(T)], {li: SEC[si][li][0] for li in FULL})
    del SEC
torch.cuda.empty_cache(); KS = torch.stack(KSl); WG = torch.stack(WGl).to(DEV); del KSl, WGl; print('P STREAMS', len(SROW), tuple(KS.shape), round(el()), flush=True)
# ---------------- queries
QS = []; TXT = {}
def tq_of(stem, qid):
    if stem not in TXT:
        f = f'{B}/results/r111/text/{stem}.npz'; TXT[stem] = None
        if os.path.exists(f): z = np.load(f); TXT[stem] = ({str(i): j for j, i in enumerate(z['ids'])}, z['tq'].astype(np.float32))
    t = TXT[stem]; return None if t is None or qid not in t[0] else t[1][t[0][qid]]
skip = collections.Counter()
for S_, L_ in (('vtr', VFIT), ('vsel', VSEL)):
    for q in L_: QS.append(dict(set=S_, row=SROW[('vw', q['s'], q['a'])], ng=q['n'], pos=q['pos'], ids=PS + tid(SE[q['si']]['s']), SS='val', mp=QMP + GWS * q['n'], stem=q['video'], tq=EVS[q['si']]))
for q, S in enumerate(VV): QS.append(dict(set='vval', row=SROW[('vv', q)], ng=S['n'], pos=[S['j']], ids=PS + S['tg'], SS='val', mp=QMP + GWS * S['n'], stem=S['video'], tq=S['e']))
if A2.vm:
    for it in items:
        if len(it['ev']) >= it['nT']: skip['train_full'] += 1; continue
        QS.append(dict(set='tr', row=SROW[('tr', it['si'])], ng=it['nT'], pos=it['ev'], ids=ids_of('val', it['x'], 0), SS='val', mp=QMP + GWS * it['nT'], stem=it['x']['stem'], tq=tq_of(it['x']['stem'], it['id'])))
for it in VALI:
    T = BYV[it['video']]['nT']; pos = sorted(set(int(a) for a in it['segs']))
    if len(pos) >= T: skip['val_full'] += 1; continue
    QS.append(dict(set='val', row=SROW[('val', it['video'])], ng=T, pos=pos, ids=ids_of('val', it['x'], 0), SS='val', mp=QMP + GWS * T, stem=it.get('stem', it['video']), tq=tq_of(it['x']['stem'], it['id']), x=it['x']))
for it in LVBI:
    sp, qmap, tqv = LSP[it['video']]; T = len(sp); G = groups_for(T); ev = ev_of(it, dict(sp=sp)); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]
    if len(evg) >= len(G): skip['lvb_full'] += 1; continue
    QS.append(dict(set='lvb', row=SROW[('lvb', it['video'])], ng=len(G), pos=evg, ids=ids_of('lvb', it['x'], 0), SS='lvb', mp=QMP + GWS * T, stem=it['video'], tq=tqv[qmap[int(it['id'])]] if int(it['id']) in qmap else None))
N = len(QS); H = torch.zeros(N, nL, 2048, dtype=torch.float16, device=DEV); QH = torch.zeros(N, nL, HQn, DH, dtype=torch.float16, device=DEV); COS = None; SIN = None; tf = time.time()
with torch.no_grad():
    for S_ in ('vtr', 'vsel', 'vval', 'tr', 'val', 'lvb'):
        ix = [i for i, q in enumerate(QS) if q['set'] == S_]; bq = A2.bsq
        for a in range(0, len(ix), bq):
            ch = ix[a:a + bq]; idl = [QS[i]['ids'] for i in ch]; readY(QS[ch[0]]['SS'], idl, [QS[i]['mp'] for i in ch]); ar = torch.arange(len(ch), device=DEV); last = torch.tensor([len(t) - 1 for t in idl], device=DEV); ci = torch.tensor(ch, device=DEV)
            for j, li in enumerate(FULL):
                h, (cos, sin) = HS[li]; hl = h[ar, last]; H[ci, j] = hl.to(torch.float16); QH[ci, j] = torch.chunk(lm.layers[li].self_attn.q_proj(hl).view(len(ch), HQn, 2 * DH), 2, dim=-1)[0].to(torch.float16)
                if j == 0:
                    cs = cos.expand(len(ch), -1, -1) if cos.shape[0] == 1 else cos; sn = sin.expand(len(ch), -1, -1) if sin.shape[0] == 1 else sin
                    if COS is None: COS = torch.zeros(N, cs.shape[-1], device=DEV); SIN = torch.zeros(N, cs.shape[-1], device=DEV); print('P cos shape', tuple(cos.shape), flush=True)
                    COS[ci] = cs[ar, last].float(); SIN[ci] = sn[ar, last].float()
OUT['sec_query_features'] = round(time.time() - tf, 1); OUT['n_queries'] = N
ROW = torch.tensor([q['row'] for q in QS], device=DEV); POS = torch.zeros(N, GM, dtype=torch.bool, device=DEV); VALID = torch.zeros(N, GM, dtype=torch.bool, device=DEV)
for i, q in enumerate(QS): POS[i, q['pos']] = True; VALID[i, :q['ng']] = True
HASTQ = torch.tensor([q['tq'] is not None for q in QS], device=DEV); TQ = torch.zeros(N, 2048, device=DEV)
for i, q in enumerate(QS):
    if q['tq'] is not None: TQ[i] = torch.from_numpy(np.asarray(q['tq'], dtype=np.float32))
QW = torch.stack([lm.layers[li].self_attn.q_norm.weight.detach().float() for li in FULL]); QEPS = float(lm.layers[FULL[0]].self_attn.q_norm.eps); SCALE = float(lm.layers[FULL[0]].self_attn.scaling)
NOFIT = torch.tensor([i for i, q in enumerate(QS) if q['set'] in ('vsel', 'vval', 'val', 'lvb')], device=DEV); HR = H[NOFIT].float().pow(2).mean((0, 2)).sqrt()   # same in every job
vmst = sorted({q['stem'] for q in QS if q['set'] == 'tr'}); vmheld = set(random.Random(119).sample(vmst, max(1, len(vmst) // 10))) if vmst else set()
vtr = [i for i, q in enumerate(QS) if q['set'] == 'vtr']; vsel = [i for i, q in enumerate(QS) if q['set'] == 'vsel']
mfit = [i for i, q in enumerate(QS) if q['set'] == 'tr' and q['stem'] not in vmheld]; msel = [i for i, q in enumerate(QS) if q['set'] == 'tr' and q['stem'] in vmheld]
I = {k: torch.tensor(v, device=DEV, dtype=torch.long) for k, v in dict(fit=vtr + mfit, sel=vsel + msel, vval=[i for i, q in enumerate(QS) if q['set'] == 'vval'], val=[i for i, q in enumerate(QS) if q['set'] == 'val'], lvb=[i for i, q in enumerate(QS) if q['set'] == 'lvb']).items()}
OUT['n'] = {k: int(len(v)) for k, v in I.items()}; OUT['n_vm_fit'] = len(mfit); OUT['n_vm_sel'] = len(msel); OUT['skipped_full_evidence'] = dict(skip); OUT['no_text_vector'] = {k: int((~HASTQ[v]).sum()) for k, v in I.items()}; OUT['sec_features'] = round(el(), 1)
print('P FEATS', json.dumps(OUT['n']), json.dumps(OUT['skipped_full_evidence']), json.dumps(OUT['no_text_vector']), 'sec_query_features', OUT['sec_query_features'], round(el()), flush=True)
def qvec(idx, j, W=None):
    q = QH[idx, j].float()
    if W is not None: q = q + ((H[idx, j].float() / HR[j]) @ W.t()).view(-1, HQn, DH)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + QEPS) * (1.0 + QW[j]); return apply_rotary_pos_emb(q[:, :, None], q[:, :, None], COS[idx][:, None], SIN[idx][:, None])[0][:, :, 0]
def kscore(q, idx, j, reduce):
    K = KS[ROW[idx], j].float(); sc = torch.einsum('bkrd,bgjkd->bkrgj', q.view(len(idx), NKV, HQn // NKV, DH), K) * SCALE; return sc.mean((1, 2, 4)) if reduce == 'mean' else sc.amax((1, 2, 4))
# check of the reconstruction (m119p verbatim): path-2 attention of the gated read (gates 0) vs softmax of the reconstructed scores
with torch.no_grad():
    GP.data.zero_(); R9['qlora'] = False; md = 0.0
    for i in I['val'][:3].tolist():
        q = QS[i]; name = [k for k, v in SROW.items() if v == q['row']][0][1]; W_ = W_of(BYV[name]); KVs = kv_batched(W_, range(len(W_))); R9['probe'] = {}; gread('val', q['x'], 0, q['mp'], flat(KVs), 4); pr = R9['probe']; R9['probe'] = None
        for j, li in enumerate(FULL):
            qv = qvec(torch.tensor([i], device=DEV), j); K = KS[q['row'], j].float()[:q['ng']]; sc = torch.einsum('krd,gjkd->krgj', qv.view(NKV, HQn // NKV, DH), K) * SCALE; p = torch.softmax(sc.reshape(HQn, -1), -1).cpu(); md = max(md, float((p - pr[li]).abs().max()))
    OUT['reconstruction_check_max_prob_diff'] = md; print('P CHECK', md, flush=True)
# ---------------- scorers (m119p verbatim; KR over the base rows, chunked)
class P0(nn.Module):
    def __init__(s): super().__init__(); s.b = nn.Parameter(torch.zeros(10))
    def forward(s, idx): ng = VALID[idx].sum(1, keepdim=True).float(); rel = (torch.arange(GM, device=DEV)[None].float() + 0.5) / ng; return s.b[(rel * 10).clamp(max=9).long().clamp(min=0)]
class P1(nn.Module):
    def __init__(s, layers, reduce='mean', train_w=True): super().__init__(); s.layers = layers; s.reduce = reduce; s.W = nn.Parameter(torch.zeros(len(layers), HQn * DH, 2048), requires_grad=train_w); s.tau = nn.Parameter(torch.zeros(len(layers)))
    def forward(s, idx): return sum(torch.exp(s.tau[a]) * kscore(qvec(idx, j, s.W[a]), idx, j, s.reduce) for a, j in enumerate(s.layers))
_ss = 0.0; _nn = 0
for r0 in range(0, NBASE, 32): _k = KS[r0:min(r0 + 32, NBASE)].float(); _ss += float(_k.pow(2).sum()); _nn += _k.numel(); del _k
KR = torch.tensor(math.sqrt(_ss / _nn), device=DEV); OUT['KR'] = float(KR)
class P2(nn.Module):
    def __init__(s, layers, kind='mean'): super().__init__(); s.layers = layers; s.kind = kind; dk = NKV * DH * (1 if kind == 'mean' else GWS); s.A = nn.ModuleList([nn.Linear(2048, 256, bias=False) for _ in layers]); s.B = nn.ModuleList([nn.Linear(dk, 256, bias=False) for _ in layers])
    def forward(s, idx):
        tot = 0
        for a, j in enumerate(s.layers):
            K = KS[ROW[idx], j].float() / KR; kb = K.mean(2).reshape(len(idx), GM, -1) if s.kind == 'mean' else K.reshape(len(idx), GM, -1); tot = tot + torch.einsum('bd,bgd->bg', s.A[a](H[idx, j].float() / HR[j]), s.B[a](kb))
        return tot
WGn = F2.normalize(WG, dim=-1); TQn = F2.normalize(TQ, dim=-1)
class P3(nn.Module):
    def __init__(s): super().__init__(); s.A = nn.Linear(2048, 256, bias=False); s.B = nn.Linear(2048, 256, bias=False)
    def forward(s, idx): return torch.einsum('bd,bgd->bg', s.A(TQn[idx]), s.B(WGn[ROW[idx]]))
class P3cos(nn.Module):
    def forward(s, idx): return torch.einsum('bd,bgd->bg', TQn[idx], WGn[ROW[idx]])
def logits(m, idx): return m(idx).masked_fill(~VALID[idx], float('-inf'))
def loss_of(m, idx): lg = logits(m, idx); return (torch.logsumexp(lg, -1) - torch.logsumexp(lg.masked_fill(~POS[idx], float('-inf')), -1)).mean()
@torch.no_grad()
def metrics(m, idx, need_tq=False):
    if need_tq: idx = idx[HASTQ[idx]]
    rk = []
    for a in range(0, len(idx), 256):
        ii = idx[a:a + 256]; lg = logits(m, ii); order = lg.argsort(-1, descending=True); hit = torch.gather(POS[ii], 1, order); rk.append(hit.float().argmax(1) + 1)
    rk = torch.cat(rk).float(); return dict(n=int(len(idx)), top1=round(float((rk == 1).float().mean()), 4), top3=round(float((rk <= 3).float().mean()), 4), mrr=round(float((1 / rk).mean()), 4), chance=round(float((POS[idx].sum(1).float() / VALID[idx].sum(1).float()).mean()), 4))
FITLOG = []
def fit(make, tr, lrs, wds, epochs=30, bs=256, need_tq=False, name=''):
    if need_tq: tr = tr[HASTQ[tr]]
    best = None
    for lr in lrs:
        for wd in wds:
            t1 = time.time(); torch.manual_seed(119); m = make().to(DEV); ps = [p for n_, p in m.named_parameters() if n_ != 'tau' and p.requires_grad]
            opt = torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=wd)] + ([dict(params=[m.tau], lr=1e-2, weight_decay=0.0)] if hasattr(m, 'tau') else [])); bst = (-1.0, None, 0); curve = []
            for ep in range(epochs):
                perm = tr[torch.randperm(len(tr), device=DEV)]
                for a in range(0, len(perm), bs): l = loss_of(m, perm[a:a + bs]); opt.zero_grad(set_to_none=True); l.backward(); opt.step()
                if (ep + 1) % 5 == 0:
                    v = metrics(m, I['sel'], need_tq)['mrr']; curve.append((ep + 1, v))
                    if v > bst[0]: bst = (v, {k: t.detach().clone() for k, t in m.state_dict().items()}, ep + 1)
            FITLOG.append(dict(name=name, lr=lr, wd=wd, sel_mrr_by_epoch=curve, sec=round(time.time() - t1, 1))); print('P FIT', json.dumps(FITLOG[-1]), round(el()), flush=True)
            if best is None or bst[0] > best[0]: best = (bst[0], bst[1], dict(lr=lr, wd=wd, epochs=bst[2], final_train_loss=round(float(l), 4)))
            del m, opt
    m = make().to(DEV); m.load_state_dict(best[1]); return m, best[2]
ROWS = []; SETS = ('fit', 'sel', 'vval', 'val', 'lvb')
def report(name, m, hp=None, need_tq=False):
    r = dict(name=name, hp=hp, **{k: metrics(m, I[k], need_tq) for k in SETS}); ROWS.append(r); print('P ROW', json.dumps(r, ensure_ascii=False), round(el()), flush=True); return r
ALL = list(range(nL)); EPO = 30 if not A2.smoke else 5
def save():
    OUT.update(rows=ROWS, fits=FITLOG, sec_total=round(el(), 1)); fo = f'{R19}/probe_{TAG}.json'; json.dump(OUT, open(fo + '.tmp', 'w'), indent=1, ensure_ascii=False); os.replace(fo + '.tmp', fo)
report('P1 冻结的查询（W = 0，不训练）', P1(ALL, 'mean', False).to(DEV)); report('WeMM 余弦（不训练）', P3cos().to(DEV), None, True)
if A2.p0: m, hp = fit(P0, I['fit'], [1e-1], [0.0], epochs=20 if not A2.smoke else 5, name='P0'); report('P0 只用位置', m, hp)
save()
m1, hp1 = fit(lambda: P1(ALL, 'mean'), I['fit'], [1e-5, 1e-4, 1e-3], [0.0, 0.1], epochs=EPO, name='P1'); report('P1 查询侧满秩映射，键不动', m1, hp1); del m1; save()
m2, hp2 = fit(lambda: P2(ALL, 'mean'), I['fit'], [1e-4, 1e-3], [0.0, 0.1], epochs=EPO, name='P2'); report('P2 两侧都可学（平均键）', m2, hp2); del m2; save()
m3, hp3 = fit(P3, I['fit'], [1e-4, 1e-3], [0.0, 0.1], epochs=EPO, need_tq=True, name='P3'); report('P3 WeMM 双线性', m3, hp3, True); del m3
OUT['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1); save(); print('PROBE_DONE132', TAG, round(el()), flush=True)
