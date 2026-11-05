"""ovo-43 (2026-11-02): is the correct answer decodable from the visual representation for difficulty-2 questions?
Evidence clip only, encoding as ovo-38 clip runs (m39lib default: 2 fps, 2 frames per 1-s chunk, 98-112 tokens per chunk, chunk
timestamps unchanged, clip = [a-5, b+5] s, block prefill). Per question, identical answer suffix:
  C own clip   O other-video clip (same chunk times / timestamps, frames of the next video in the full LVBench list)   Q question only.
Saved per question (fp16 npz): res{C,O,Q} answer-position residual after every block (NL, d); vis{C,O} mean over the EVIDENCE chunks'
visual tokens of the input embedding (row 0) and of every block output (rows 1..NL); opt{C,O} mean over each option's text tokens
inside the answer suffix after every block (NL, 4, d); optE context-free option embedding (option text alone through the LM; NL, 4, d)."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--block', type=int, default=48)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
OUT = os.path.abspath(args.out); NPZ = os.path.join(os.path.dirname(OUT), 'npz'); os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VSEL = SEL['videos']; VALL = SEL['donors_from']
D = lm.config.hidden_size
def clipks(x, nC):   # identical to mech40.clipks
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
def cost(v):
    c = 0
    for i, s in QS.items():
        x = QALL[i]
        if x['video_rel'] == v: c += 20 + (float(x['ev_b']) - float(x['ev_a']) + 10)
    return c
order = sorted(VSEL, key=lambda v: (-cost(v), v)); load = [0.0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += cost(v)
vids = assign[args.part] if not args.smoke else [v for v in sorted(VSEL, key=cost) if sum(QALL[i]['video_rel'] == v for i in QS) >= 2][:2]
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
ACC = {'on': False, 'mask': None, 'sum': None}
def _post(i):
    def h(mod, inp, out):
        if ACC['on'] and bool(ACC['mask'].any()):
            o = out[0] if isinstance(out, tuple) else out; ACC['sum'][i + 1] += o[0][ACC['mask']].float().sum(0)
        return None
    return h
def _pre0(mod, a, kw):
    if ACC['on'] and bool(ACC['mask'].any()):
        hs = a[0] if a else kw['hidden_states']; ACC['sum'][0] += hs[0][ACC['mask']].float().sum(0)
    return None
for _i, _l in enumerate(lm.layers): _l.register_forward_hook(_post(_i))
lm.layers[0].register_forward_pre_hook(_pre0, with_kwargs=True)
@torch.no_grad()
def prefill_acc(S, evj, block):
    """m39lib.prefill (block prefill) plus the mean over visual tokens of chunks evj (local indices) of the input and every block output."""
    sp = S['spans']; n = len(sp); ids = S['ids']; em = torch.zeros(len(ids), dtype=torch.bool, device=DEV)
    for j in evj: a, b = sp[j]; em[a:b] = True
    em &= ids == VTOK; nv = int(em.sum()); assert nv > 0
    cache = fwd(S, 0, S['P'], None); ACC['sum'] = torch.zeros(NL + 1, D, device=DEV)
    try:
        for i in range(0, n, block):
            ks = list(range(i, min(i + block, n))); visb(S, ks); a, b = sp[ks[0]][0], sp[ks[-1]][1]
            ACC['mask'] = em[a:b]; ACC['on'] = True; cache = fwd(S, a, b, cache, ks); ACC['on'] = False
            for k in ks: S['VC'].pop(k, None)
    finally: ACC['on'] = False
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache, maxpos(S, n - 1), (ACC['sum'] / nv).half().cpu(), nv
def opt_spans(x, post):
    """token index lists of each option's text inside the answer suffix (exactly the ids of m39lib.suffix)."""
    txt = '\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + post
    enc = proc.tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True); off = enc['offset_mapping']
    c0 = 1 + len(x['question']) + 1; spans = []
    for j, o in enumerate(x['options']):
        line = f'{"ABCD"[j]}. {o}'; assert txt[c0:c0 + len(line)] == line, (txt[c0:c0 + 40], line)
        s, e = c0 + 3, c0 + len(line); tk = [t for t, (u, w) in enumerate(off) if w > s and u < e]
        if not tk: tk = [t for t, (u, w) in enumerate(off) if w > c0 and u < e]
        spans.append(tk); c0 += len(line) + 1
    return enc['input_ids'], spans
@torch.no_grad()
def opt_ctx(res, spans):
    C = res['cap']; out = torch.zeros(NL, 4, D, dtype=torch.float16)
    for i in range(NL):
        h = C[('block', i)].float()
        for j, tk in enumerate(spans): out[i, j] = h[tk].mean(0).half().cpu()
    return out
@torch.no_grad()
def opt_free(x):
    out = torch.zeros(NL, 4, D, dtype=torch.float16)
    for j, o in enumerate(x['options']):
        ids = torch.tensor(proc.tokenizer.encode(' ' + str(o), add_special_tokens=False), device=DEV); ST['cap'] = {}
        lm(input_ids=ids[None], position_ids=torch.arange(len(ids), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=False)
        for i in range(NL): out[i, j] = ST['cap'][('block', i)].float().mean(0).half().cpu()
        ST['cap'] = None
    return out
def R4(t): return [[round(float(u), 4) for u in r] for r in t] if t.dim() == 2 else [round(float(u), 4) for u in t]
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
print('part', args.part, 'videos', len(vids), 'encoding fps %.1f chunk s %.1f tokens %d-%d' % (FPS, CS, TLO, THI), flush=True)
from concurrent.futures import ThreadPoolExecutor
JOBS = []
for v in vids:
    qs = sorted(i for i in QS if QALL[i]['video_rel'] == v and i not in DONE)
    if args.smoke: qs = qs[:args.smoke]
    JOBS += [(v, i) for i in qs]
VC = {}
def decode(j):
    """all frame decoding happens in this single worker thread (decord readers are not shared with the main thread)."""
    v, i = JOBS[j]
    if v not in VC:
        VC.clear(); V = Vid(v); donor = VALL[(VALL.index(v) + 1) % len(VALL)]; VC[v] = (V, donor, Vid(donor, wh=(V.W, V.H)))
    V, donor, Dv = VC[v]; x = QALL[i]; ks, evk = clipks(x, V.nC)
    return V.nC, donor, ks, evk, V.frames(ks), Dv.frames([k % Dv.nC for k in ks])
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode, 0)} if JOBS else {}
for jj, (v, i) in enumerate(JOBS):
    if True:
        t1 = time.time(); nC, donor, ks, evk, frC, frO = fut.pop(jj).result()
        if jj + 1 < len(JOBS): fut[jj + 1] = EX.submit(decode, jj + 1)
        tw = time.time() - t1; x = QALL[i]; assert len(x['options']) == 4; evj = [j for j, k in enumerate(ks) if k in set(evk)]
        Sc = build(frC, ks, nC); assert Sc['post'] == post_q; sid = suffix(x, Sc['post'])
        ids2, spans = opt_spans(x, Sc['post']); assert ids2 == sid.tolist(), 'suffix tokenisation mismatch'
        cc, mpc, visC, nvC = prefill_acc(Sc, evj, args.block)
        rC = apass(cc, mpc, sid, cap=True, lens=True); optC = opt_ctx(rC, spans); del cc
        So = build(frO, ks, nC); co, mpo, visO, nvO = prefill_acc(So, evj, args.block)
        rO = apass(co, mpo, sid, cap=True, lens=True); optO = opt_ctx(rO, spans); del co
        rQ = apass(cq, mpq, sid, lens=True); optE = opt_free(x)
        np.savez_compressed(f'{NPZ}/{i}.npz', resC=rC['res_last'].half().numpy(), resO=rO['res_last'].half().numpy(), resQ=rQ['res_last'].half().numpy(),
                            visC=visC.numpy(), visO=visO.numpy(), optC=optC.numpy(), optO=optO.numpy(), optE=optE.numpy())
        row = dict(id=i, video=v, donor=donor, grp=QS[i]['grp'], kind=QS[i]['kind'], gt=x['gt'], ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]], nvisC=nvC, nvisO=nvO,
                   ntok_opt=[len(t) for t in spans], lgC=R4(rC['lg']), lgO=R4(rO['lg']), lgQ=R4(rQ['lg']), lensC=R4(rC['lens']), lensO=R4(rO['lens']),
                   sec_q=round(time.time() - t1, 1), sec_wait_decode=round(tw, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); del rC, rO, rQ, Sc, So; torch.cuda.empty_cache()
        if args.smoke: print('smoke q', i, 'C', row['lgC'], 'O', row['lgO'], 'gt', x['gt'], 'nvis', nvC, nvO, 'opt tokens', row['ntok_opt'], 'sec', row['sec_q'], 'wait', row['sec_wait_decode'],
                             'GB peak %.1f' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
        if jj % 10 == 0: print(jj + 1, '/', len(JOBS), v, i, 'sec', row['sec_q'], 'wait', row['sec_wait_decode'], flush=True)
print('ALL_DONE', flush=True)
