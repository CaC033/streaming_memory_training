"""ovo-44 (2026-11-02) dilution dose curve (prereg reports/_44_PREREG_dilution_dose.md), Qwen3.5-9B, mainstream encoding.
Per video, content type T in (same, shuf, other, black), dose k in (1, 4, 16, 64) units of 16 s:
  context = [prefix][k units at their own time slots, time order][evidence clip of the question at its own slots] + answer suffix.
  Units: a nested random sample of 16-s blocks that overlap no selected clip of the video, shared by all its questions; the
  units are prefilled once per (T, k), each question's clip is appended and removed again afterwards.
  same: the video's own chunks; shuf: the same chunks permuted over the dose's slots; other: a second video's chunks at the
  same slots; black: all-zero frames (same token count). Per question also C (clip only = k 0), O (clip slots with a first
  other video's frames), Q (question only) and same16io (k 16 units and the clip together in true time order).
Readouts: letter scores in original and cyclically rotated option order, attention masses of the answer suffix on segments
(0 prefix, 1 added units, 2 clip non-evidence, 3 evidence, 4 suffix) in the 8 full-attention layers, last residual at 5 layers."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--block', type=int, default=48)
ap.add_argument('--videos', default=''); ap.add_argument('--ks', default='1,4,16,64'); ap.add_argument('--check', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
assert abs(CS - 1) < 1e-6, 'units of 16 chunks assume 1-s chunks'
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/npz', exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']
KS = [int(u) for u in args.ks.split(',')]; U = 16; TYPES = ['same', 'shuf', 'other', 'black']; RESL = [15, 19, 23, 27, 31]
def clipks(x, nC):   # as mech40
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
VQ = {v: sorted(i for i in QS if QALL[i]['video_rel'] == v) for v in VALL}
SELV = [v for v in VALL if VQ[v]]
VNC = {v: max(nvis(x['realtime']) for x in QALL.values() if x['video_rel'] == v) for v in VALL}
def vload(v):
    nC = nvis(QALL[VQ[v][0]]['realtime']); cl = sum(len(clipks(QALL[i], nC)[0]) for i in VQ[v])
    return 5440 + 272 * len(VQ[v]) + 19 * cl
if args.videos: vids = args.videos.split(',')
else:
    order = sorted(SELV, key=lambda v: (-vload(v), v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += vload(v)
    vids = assign[args.part]
vids = [v for v in vids if not os.path.exists(f'{OD}/v_{v}.jsonl')]
print('part', args.part, 'videos', len(vids), vids, flush=True)
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
EMB = model.get_input_embeddings()
def plan(v):
    """CPU side: unit slots, contents, processor outputs for own / donor frames."""
    V = Vid(v); nC = V.nC; qs = VQ[v]; CL = {i: clipks(QALL[i], nC) for i in qs}
    excl = set(k for i in qs for k in CL[i][0])
    blocks = [j for j in range(nC // U) if not any(k in excl for k in range(U * j, U * j + U))]
    rnd = random.Random('dose44:' + v); pick = rnd.sample(blocks, min(KS[-1], len(blocks)))
    SL = {k: sorted(U * j + t for j in pick[:k] for t in range(U)) for k in KS if k <= len(pick)}
    if KS[-1] not in SL: SL[KS[-1]] = sorted(U * j + t for j in pick for t in range(U))   # fewer blocks than 64: all of them (flagged)
    PERM = {}
    for k, s in SL.items():
        p = list(s); random.Random(f'dose44:{v}:{k}').shuffle(p); PERM[k] = dict(zip(s, p))   # slot -> own chunk shown there
    clipsl = sorted(set(k for i in qs for k in CL[i][0])); allsl = sorted(set(SL[KS[-1]]) | set(clipsl))
    i0 = VALL.index(v); cand = [VALL[(i0 + j) % len(VALL)] for j in range(1, len(VALL))]
    d1v = next(u for u in cand if VNC[u] > max(clipsl)); d2v = next(u for u in cand if u != d1v and VNC[u] > max(SL[KS[-1]]))   # donors long enough: no repeated frames
    D1 = Vid(d1v, wh=(V.W, V.H)); D2 = Vid(d2v, wh=(V.W, V.H))
    Bown = build_inp(V.frames(allsl), allsl, nC)
    Bd1 = build_inp(D1.frames([k % D1.nC for k in clipsl]), clipsl, nC)
    Bd2 = build_inp(D2.frames([k % D2.nC for k in SL[KS[-1]]]), SL[KS[-1]], nC)
    Bbk = build_inp(np.zeros((2, V.H, V.W, 3), np.uint8), [allsl[0]], nC)
    return dict(V=V, nC=nC, qs=qs, CL=CL, SL=SL, PERM=PERM, npick=len(pick), clipsl=clipsl, allsl=allsl, d1v=d1v, d2v=d2v,
                Bown=Bown, Bd1=Bd1, Bd2=Bd2, Bbk=Bbk)
@torch.no_grad()
def feats(Bc):
    inp = Bc['inp']; pv = inp['pixel_values_videos']; grid = inp['video_grid_thw']; offs = np.cumsum([0] + grid.prod(-1).tolist()); out = {}
    for j0 in range(0, len(Bc['ks']), 48):
        j1 = min(len(Bc['ks']), j0 + 48)
        vo = model.model.get_video_features(pv[offs[j0]:offs[j1]].to(DEV), grid[j0:j1].to(DEV), return_dict=True)
        po = list(vo.pooler_output); assert len(po) == j1 - j0
        for s, t in zip(Bc['ks'][j0:j1], po): out[s] = t.to(torch.bfloat16)
    return out
def library(Bc):
    """per slot: token ids, positions relative to the span start, extent; plus prefix ids / positions."""
    S = build_gpu(Bc); ids, pos, P = S['ids'], S['pos'], S['P']
    assert int(pos[:, :, :P].max()) == P - 1 and bool((pos[:, :, P] == P).all())
    lib = {}
    for j, s in enumerate(Bc['ks']):
        a, b = S['spans'][j]; p = pos[:, :, a:b]; st = int(p[0, 0, 0]); assert bool((p[:, :, 0] == st).all())
        if j > 0: assert st == int(pos[:, :, :a].max()) + 1, ('span start', j)
        lib[s] = (ids[a:b].clone(), p - st, int((p - st).max()) + 1, int((ids[a:b] == VTOK).sum()))
    # the first chunk after the prefix starts with a merged token ('.<'); later chunks start with '<' -> store the plain form, merge at use
    s0, s1 = Bc['ks'][0], Bc['ks'][1]; tm = int(lib[s0][0][0]); tg = int(lib[s1][0][0])
    assert proc.tokenizer.decode([tg]) == '<' and proc.tokenizer.decode([tm]).endswith('<'), (proc.tokenizer.decode([tm]), proc.tokenizer.decode([tg]))
    lib[s0][0][0] = tg; TOK['merged'] = tm
    return lib, ids[:P], pos[:, :, :P], P, S
TOK = {}
@torch.no_grad()
def run_seq(cache, slots, fl, cur, LIB, first=False):
    """append chunks `slots` (content features fl, aligned) at running position cur; first: right after the prefix."""
    for j0 in range(0, len(slots), args.block):
        sl = slots[j0:j0 + args.block]; ids, ps = [], []
        for s in sl: t, r, ext, _ = LIB[s]; ids.append(t); ps.append(r + cur); cur += ext
        ids = torch.cat(ids)
        if first and j0 == 0: ids[0] = TOK['merged']
        e = EMB(ids[None]); m = ids == VTOK; e[0, m] = torch.cat(fl[j0:j0 + args.block], 0)
        cache = lm(inputs_embeds=e, position_ids=torch.cat(ps, 2), past_key_values=cache, use_cache=True).past_key_values
    return cache, cur
@torch.no_grad()
def new_cache(pid, ppos): return lm(inputs_embeds=EMB(pid[None]), position_ids=ppos, use_cache=True).past_key_values
def kidseg(P, segs, LIB):   # segs: list of (slot, seg id)
    return torch.cat([torch.zeros(P, dtype=torch.long, device=DEV)] + [torch.full((LIB[s][0].shape[0],), g, dtype=torch.long, device=DEV) for s, g in segs])
def rot(x): y = dict(x); y['options'] = x['options'][1:] + x['options'][:1]; return y   # shown j = original (j+1)%4
def R4(t): return [round(float(u), 4) for u in t]
def passes(cache, mp, i, kid, SID, rec):
    rA = apass(cache, mp, SID[i][0], lens=True, att=None if kid is None else dict(kid=kid, nseg=4))
    rR = apass(cache, mp, SID[i][1])
    rec['lg'] = R4(rA['lg']); rec['lgR'] = R4(np.roll(rR['lg'].numpy(), 1))
    rec['res'] = rA['res_last'][RESL].half().numpy()
    if kid is not None: rec['am'] = rA['att']['mean'].half().numpy(); rec['al'] = rA['att']['last'].half().numpy()
def trim(cache, n, st):
    for li in FULL:
        Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, :n]; Lr.values = Lr.values[:, :, :n]
    set_lin(cache, st)
def one_video(pl):
    v = pl['V'].v; t0 = time.time(); qs = pl['qs']
    if args.smoke: qs = qs[:args.smoke]
    FOWN = feats(pl['Bown']); FD1 = feats(pl['Bd1']); FD2 = feats(pl['Bd2']); FBK = feats(pl['Bbk'])[pl['allsl'][0]]
    LIB, pid, ppos, P, Sown = library(pl['Bown']); del pl['Bown'], pl['Bd1'], pl['Bd2'], pl['Bbk']
    for s in LIB: assert LIB[s][3] == FOWN[s].shape[0] == FBK.shape[0]
    SID = {i: (suffix(QALL[i], post_q), suffix(rot(QALL[i]), post_q)) for i in qs}
    out = {i: dict(id=i, video=v, grp=QS[i]['grp'], match=QS[i].get('match'), gt=QALL[i]['gt'], nC=pl['nC'], ks=[pl['CL'][i][0][0], pl['CL'][i][0][-1]],
                   evk=[pl['CL'][i][1][0], pl['CL'][i][1][-1]], d1v=pl['d1v'], d2v=pl['d2v'], npick=pl['npick'], cond={}) for i in qs}
    def clipsegs(i): ev = set(pl['CL'][i][1]); return [(s, 3 if s in ev else 2) for s in pl['CL'][i][0]]
    tf = time.time() - t0
    for i in qs:   # k = 0 (C), other-video clip (O), question only (Q)
        cl = pl['CL'][i][0]
        for nm, F in (('C', FOWN), ('O', FD1)):
            cache, cur = run_seq(new_cache(pid, ppos), cl, [F[s] for s in cl], P, LIB, first=True); rec = {}
            passes(cache, cur - 1, i, kidseg(P, clipsegs(i), LIB), SID, rec); out[i]['cond'][nm] = rec; del cache
        rec = {}; passes(cq, mpq, i, None, SID, rec); out[i]['cond']['Q'] = rec
    tim = {}
    for T in TYPES:
        for k in KS:
            if k not in pl['SL']: continue
            t1 = time.time(); sl = pl['SL'][k]
            if T == 'same': fl = [FOWN[s] for s in sl]
            elif T == 'shuf': fl = [FOWN[pl['PERM'][k][s]] for s in sl]
            elif T == 'other': fl = [FD2[s] for s in sl]
            else: fl = [FBK] * len(sl)
            cache, curU = run_seq(new_cache(pid, ppos), sl, fl, P, LIB, first=True); nU = cache.layers[FULL[0]].keys.shape[2]; useg = [(s, 1) for s in sl]
            for i in qs:
                st = lin_states(cache); cl = pl['CL'][i][0]
                cache, cur = run_seq(cache, cl, [FOWN[s] for s in cl], curU, LIB); rec = {}
                passes(cache, cur - 1, i, kidseg(P, useg + clipsegs(i), LIB), SID, rec); out[i]['cond'][f'{T}{k}'] = rec; trim(cache, nU, st)
            del cache; torch.cuda.empty_cache(); tim[f'{T}{k}'] = round(time.time() - t1, 1)
    t1 = time.time()
    if 16 in pl['SL']:
        for i in qs:   # k 16 own units and the clip together in true time order
            ev = set(pl['CL'][i][1]); cls = set(pl['CL'][i][0]); sl = sorted(set(pl['SL'][16]) | cls)
            segs = [(s, (3 if s in ev else 2) if s in cls else 1) for s in sl]
            cache, cur = run_seq(new_cache(pid, ppos), sl, [FOWN[s] for s in sl], P, LIB, first=True); rec = {}
            passes(cache, cur - 1, i, kidseg(P, segs, LIB), SID, rec); out[i]['cond']['same16io'] = rec; del cache
    tim['same16io'] = round(time.time() - t1, 1)
    if args.check:   # direct build of k 1 own units + clip (same order) must give the same ids, positions and scores
        i = qs[-1]; ks1 = pl['SL'][1] + pl['CL'][i][0]; Sd = build(pl['V'].frames(ks1), ks1, pl['nC']); cd, mpd = prefill(Sd, args.block)
        ids = torch.cat([pid] + [LIB[s][0] for s in ks1]).clone(); ids[len(pid)] = TOK['merged']; print('CHECK ids equal', bool(torch.equal(ids, Sd['ids'])), flush=True)
        cur = P; ps = [ppos]
        for s in ks1: ps.append(LIB[s][1] + cur); cur += LIB[s][2]
        print('CHECK pos equal', bool(torch.equal(torch.cat(ps, 2), Sd['pos'])), 'mp', cur - 1, mpd, flush=True)
        rd = apass(cd, mpd, SID[i][0]); print('CHECK lg direct', R4(rd['lg']), 'stitched', out[i]['cond']['same1']['lg'], flush=True); del cd, Sd
        for i in qs: print('CHECK rot', i, 'gt', QALL[i]['gt'], 'C', int(np.argmax(out[i]['cond']['C']['lg'])), 'C rotated', int(np.argmax(out[i]['cond']['C']['lgR'])), flush=True)
        print('CHECK span0 head', proc.tokenizer.decode(LIB[pl['allsl'][0]][0][:6].tolist()), '| span1 head', proc.tokenizer.decode(LIB[pl['allsl'][1]][0][:6].tolist()), flush=True)
    rows = []
    for i in qs:
        r = out[i]; cn = list(r['cond'].keys())
        np.savez_compressed(f'{OD}/npz/{i}.npz', cond=np.array(cn), res=np.stack([r['cond'][c].pop('res') for c in cn]),
                            am=np.stack([r['cond'][c].pop('am') for c in cn if 'am' in r['cond'][c]]), al=np.stack([r['cond'][c].pop('al') for c in cn if 'al' in r['cond'][c]]),
                            amcond=np.array([c for c in cn if c != 'Q']))
        rows.append(json.dumps(r))
    r0 = out[qs[0]]
    rows.append(json.dumps(dict(video=v, meta=1, sec_feat=round(tf, 1), sec=tim, sec_total=round(time.time() - t0, 1), nslots={k: len(s) for k, s in pl['SL'].items()},
                                ntok_unit64=sum(LIB[s][0].shape[0] for s in pl['SL'][KS[-1]]), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))))
    if not args.smoke:
        open(f'{OD}/v_{v}.jsonl.tmp', 'w').write('\n'.join(rows) + '\n'); os.replace(f'{OD}/v_{v}.jsonl.tmp', f'{OD}/v_{v}.jsonl')
    else: open(f'{OD}/smoke_{v}.jsonl', 'w').write('\n'.join(rows) + '\n')
    print(v, 'q', len(qs), 'total s', round(time.time() - t0, 1), 'feat s', round(tf, 1), tim, 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    torch.cuda.reset_peak_memory_stats()
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = EX.submit(plan, vids[0]) if vids else None
for vi, v in enumerate(vids):
    pl = fut.result(); fut = EX.submit(plan, vids[vi + 1]) if vi + 1 < len(vids) else None
    one_video(pl); del pl; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)

