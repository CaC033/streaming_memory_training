"""ovo-41 / ovo-42 runner (prereg reports/_41_PREREG_*.md, _42_PREREG_*.md). One full-KV prefill per video (ovo-38/40 encoding), then:
 all questions: unchanged read (flash) + 6 replacement reads (layers 15/19/23, answer time only)
 difficulty-1 (in-run, ovo-38/40 rows) and right controls with evidence <= 600 s:
   ovo-41 content control: evidence KV spliced with own frames / other-video frames encoded in a short context; unchanged + 6 reads each
   ovo-42 re-read: append own evidence / random same-length span of the same video / other-video frames at the evidence times."""
import os, sys, json, time, math, argparse, glob
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=32)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m41lib import *
import torch, numpy as np
assert FPS == 2 and CS == 1
SETTINGS = [('seg 1s K8', dict(mode='seg', sl=1, K=8)), ('seg 1s K32', dict(mode='seg', sl=1, K=32)), ('seg 10s K8', dict(mode='seg', sl=10, K=8)),
            ('gate p99 b1', dict(mode='gate', sl=1, p=0.99, beta=1.0)), ('gate p99.9 b1', dict(mode='gate', sl=1, p=0.999, beta=1.0)),
            ('gate p99 b2', dict(mode='gate', sl=1, p=0.99, beta=2.0))]
BAD = {1599, 3479, 3485, 2810}; MAXEV = 600
OUT = os.path.abspath(args.out); os.makedirs(os.path.dirname(OUT), exist_ok=True)
ROWS = {}
for f in sorted(glob.glob(f'{B}/results/r40_pooled/full_p*.jsonl')):
    for l in open(f):
        r = json.loads(l); ROWS.setdefault(r['id'], r)
ROWS = {i: r for i, r in ROWS.items() if i not in BAD}
for r in ROWS.values():
    lf, lc = np.array(r['lgF']), np.array(r['lgC']); r['D1'] = int(lf.argmax() != r['gt'] and lc.argmax() == r['gt'])
need = {}
for r in ROWS.values(): need[r['video']] = r['nC']
order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v] ** 1.6
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(need, key=lambda v: need[v])[0]]
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
R4 = lambda t: [round(float(u), 4) for u in t]
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); vids = [v for v in vids if any(r['video'] == v and i not in DONE for i, r in ROWS.items())]
fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
print('videos', len(vids), 'questions', sum(1 for r in ROWS.values() if r['video'] in vids), flush=True)
def summ(r, gt):
    s = r.get('share', {}); ev = float(np.mean([s[l][h] for l, h in EVH])) if s else None
    return dict(lg=R4(r['lg']), lens23=R4(r['lens'][23]), share=ev, share_layer=[float(s[l].mean()) for l in RL] if s else None)
def reads(cache, mp, sid, gt, segs, evmask, tag):
    out = {f'{tag}unchanged': summ(apass(cache, mp, sid, lens=True), gt)}
    for name, p in SETTINGS:
        seg, ns = segs[p['sl']]; par = {k: v for k, v in p.items() if k not in ('mode', 'sl')}
        out[f'{tag}{name}'] = summ(read_pass(cache, mp, sid, p['mode'], seg, ns, evmask, **par), gt)
    return out
for vi, v in enumerate(vids):
    t0 = time.time(); V, Bc = fut.pop(v).result()
    if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
    S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; nC = V.nC
    cache, mp = prefill(S, args.block); kidF = kid_of(S); tpre = time.time() - t0
    ns10 = (nC + 9) // 10; segs = {1: (kidF, nC), 10: (torch.where(kidF < nC, kidF // 10, torch.full_like(kidF, ns10)), ns10)}
    qs = sorted(i for i, r in ROWS.items() if r['video'] == v and i not in DONE)
    if args.smoke: qs = sorted(qs, key=lambda i: -ROWS[i]['D1'])[:args.smoke]
    donor = ROWS[qs[0]]['donor'] if qs else None; Dv = Vid(donor, wh=(V.W, V.H)) if donor else None; first = True
    for i in qs:
        t1 = time.time(); x = QALL[i]; r0 = ROWS[i]; gt = x['gt']; sid = suffix(x, S['post']); e0, e1 = r0['evk']; evk = list(range(e0, e1 + 1))
        evmask = (kidF >= e0) & (kidF <= e1)
        rQ = apass(cq, mpq, sid, lens=True)
        row = dict(id=i, video=v, grp=r0['grp'], task=r0['task'], kind=r0['kind'], role=r0.get('role'), D1=r0['D1'], gt=gt, nC=nC, evk=[e0, e1],
                   lgF38=r0['lgF'], lgC38=r0['lgC'], lensQ23=R4(rQ['lens'][23]), lgQ=R4(rQ['lg']), sec_prefill=round(tpre, 1))
        row['native'] = reads(cache, mp, sid, gt, segs, evmask, '')
        row['native']['plain manual'] = summ(read_pass(cache, mp, sid, 'plain', kidF, nC, evmask), gt)   # baseline evidence share (and sanity vs flash)
        if (r0['D1'] or r0.get('role') == 'control') and len(evk) <= MAXEV:
            idx = (evmask).nonzero().squeeze(1); pto = S['pos'][:, 0, idx]
            for tag, fr in (('own ', V.frames(evk)), ('other ', Dv.frames([k % Dv.nC for k in evk]))):
                kv = short_kv(fr, evk, nC, pto); old = splice(cache, idx, kv); del kv
                try: row['native'].update(reads(cache, mp, sid, gt, segs, evmask, f'spliced {tag}'))
                finally: unsplice(cache, idx, old); del old
            L_ = len(evk); cand = [s for s in range(0, nC - L_ + 1) if s + L_ <= e0 - 30 or s >= e1 + 30]
            rs = int(np.random.default_rng(i).choice(cand)) if cand else None; row['reread'] = {}
            for tag, ks, fr in (('evidence', evk, None), ('random span', list(range(rs, rs + L_)) if rs is not None else None, None), ('other video', evk, 'donor')):
                if ks is None: continue
                frames = Dv.frames([k % Dv.nC for k in ks]) if fr == 'donor' else V.frames(ks)
                rr, dt, ntok, nvis_ = reread(cache, mp, sid, frames, ks, nC)
                row['reread'][tag] = dict(lg=R4(rr['lg']), lens23=R4(rr['lens'][23]), sec=round(dt, 3), tokens=ntok, visual_tokens=nvis_, start=ks[0])
            rr, dt, ntok, nvis_ = reread(cq, mpq, sid, V.frames(evk), evk, nC)   # sanity: re-read path on an empty context should reproduce the ovo-38 evidence-clip answer (lgC38)
            row['reread']['evidence alone'] = dict(lg=R4(rr['lg']), lens23=R4(rr['lens'][23]), sec=round(dt, 3), tokens=ntok, visual_tokens=nvis_, start=evk[0])
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush(); torch.cuda.empty_cache()
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
