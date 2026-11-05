"""ovo-38 (2026-11-01) mechanism-level error analysis inside Qwen3.5-9B on LVBench (prereg reports/_38_PREREG_mechanism_errors.md).
Runs per question, identical answer suffix (question + options + instruction + assistant prefix):
  F full KV of the video up to the question time (ovo_stream6 full encoding; block prefill)   C evidence clip: same chunks restricted
  to [a-5, b+5] s, same absolute timestamps   O other-video clip: same chunk times / timestamps, frames of another video   Q question only.
mode full : F C O Q base passes with logit lens (all listed questions), attention mass of F and C on every chunk (per layer, head),
            patching sweep for questions with F wrong and C right, plus up to 2 both-right controls per video (task-matched first).
mode count: C (streamed in 1-s chunks, per-second features saved) and Q with logit lens on counting questions."""
import os, sys, json, time, math, argparse, random
ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['full', 'count']); ap.add_argument('--qsel', required=True)
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--block', type=int, default=48)
ap.add_argument('--smoke_video', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']
need = {v: max([nvis(QALL[i]['realtime']) for i in QS if QALL[i]['video_rel'] == v], default=0) for v in VALL}   # videos without questions: 0 (filtered later)
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(VALL, key=lambda v: need[v])[0]]
print('encoding fps %.1f, seconds per chunk %.1f, tokens per chunk %d-%d' % (FPS, CS, TLO, THI), flush=True)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [[round(float(u), 4) for u in r] for r in t] if t.dim() == 2 else [round(float(u), 4) for u in t]
def clipks(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]   # evidence starts at / after the last visible chunk
    return list(range(lo, hi)), evk
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
LG = [LIN[i:i + 6] for i in range(0, len(LIN), 6)]
ATT = [('attn', i) for i in FULL]; LINK = [('lin', i) for i in LIN]; MLPK = [('mlp', i) for i in range(NL)]
def P(src, keys): return {k: src['cap'][k] for k in keys}
def sweep(sid, T, rF, rC, rO, rQ):
    sw = {}
    def run(name, tgt, patch=None, last=False, state=None): sw[name] = R4(apass(*T[tgt], sid, patch=patch, last=last, state=state)['lg'])
    for i in range(NL):
        run(f'C>F block {i}', 'F', P(rC, [('block', i)])); run(f'C>F block_last {i}', 'F', P(rC, [('block', i)]), last=True)
        run(f'O>F block {i}', 'F', P(rO, [('block', i)])); run(f'F>C block {i}', 'C', P(rF, [('block', i)]))
    for li in FULL: run(f'C>F attn {li}', 'F', P(rC, [('attn', li)])); run(f'F>C attn {li}', 'C', P(rF, [('attn', li)]))
    run('C>F attn all', 'F', P(rC, ATT)); run('O>F attn all', 'F', P(rO, ATT)); run('F>C attn all', 'C', P(rF, ATT))
    for gi, gr in enumerate(LG):
        run(f'C>F lin g{gi}', 'F', P(rC, [('lin', i) for i in gr])); run(f'F>C lin g{gi}', 'C', P(rF, [('lin', i) for i in gr]))
        run(f'C>F state g{gi}', 'F', state={i: rC['state'][i] for i in gr}); run(f'F>C state g{gi}', 'C', state={i: rF['state'][i] for i in gr})
    run('C>F lin all', 'F', P(rC, LINK)); run('O>F lin all', 'F', P(rO, LINK)); run('F>C lin all', 'C', P(rF, LINK))
    run('C>F mlp all', 'F', P(rC, MLPK)); run('F>C mlp all', 'C', P(rF, MLPK))
    run('C>F state all', 'F', state=rC['state']); run('O>F state all', 'F', state=rO['state']); run('Q>F state all', 'F', state=rQ['state'])
    run('F>C state all', 'C', state=rF['state']); run('C>F attn+state', 'F', P(rC, ATT), state=rC['state'])
    run('C>F all components', 'F', P(rC, ATT + LINK + MLPK)); run('F>F self all components', 'F', P(rF, ATT + LINK + MLPK)); run('F again', 'F')
    return sw
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
def run_full():
    global vids
    vids = [v for v in vids if any(QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None for i in QS)]
    from concurrent.futures import ThreadPoolExecutor
    global EX, fut
    EX = ThreadPoolExecutor(1); fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
    for vi, v in enumerate(vids):
        oom = False
        try: one_video(vi, v)
        except torch.cuda.OutOfMemoryError: oom = True
        if oom:   # outside the except block, so the failed frame (cache, S) is released before freeing memory
            import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); print('OOM_SKIP', v, flush=True)
            if vi + 1 < len(vids) and vids[vi + 1] not in fut: fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
def one_video(vi, v):
    if True:
        qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
        t0 = time.time(); V, Bc = fut.pop(v).result()
        if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
        nC = V.nC; donor = VALL[(VALL.index(v) + 1) % len(VALL)]; Dv = Vid(donor, wh=(V.W, V.H))
        S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; tdec = time.time() - t0
        cache, mp = prefill(S, args.block); kidF = kid_of(S); tpre = time.time() - t0 - tdec
        if args.smoke: print('MEM after prefill GB %.1f (peak %.1f), tokens %d' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9, len(kidF)), flush=True)
        d1task = {QS[i]['task'] for i in qs if QS[i]['grp'] == 'D1'}; rnd = random.Random(v)
        pri = lambda i: (0 if QS[i]['grp'] == 'D1' else 1 if QS[i]['grp'] == 'right' else 2, 0 if QS[i]['task'] in d1task else 1, rnd.random())
        qs = sorted(qs, key=pri)
        if args.smoke: qs = qs[:args.smoke]
        nctl = 0
        for i in qs:
            t1 = time.time(); x = QALL[i]; assert len(x['options']) == 4; sid = suffix(x, S['post']); ks, evk = clipks(x, nC)
            Sc = build(V.frames(ks), ks, nC); cc, mpc = prefill(Sc, args.block)
            So = build(Dv.frames([k % Dv.nC for k in ks]), ks, nC); co, mpo = prefill(So, args.block)
            rF = apass(cache, mp, sid, cap=True, lens=True, att=dict(kid=kidF, nseg=nC + 1, check=bool(args.smoke)))
            rC = apass(cc, mpc, sid, cap=True, lens=True, att=dict(kid=kid_of(Sc), nseg=len(ks) + 1))
            rO = apass(co, mpo, sid, cap=True, lens=True); rQ = apass(cq, mpq, sid, cap=True, lens=True)
            if args.smoke: print('MEM after base passes GB %.1f (peak %.1f)' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9), flush=True)
            fr = int(rF['lg'].argmax()) == x['gt']; cr = int(rC['lg'].argmax()) == x['gt']
            role = 'inrun_D1' if (not fr and cr) else ('control' if (fr and cr and QS[i]['grp'] == 'right' and nctl < 2) else None)
            row = dict(id=i, video=v, donor=donor, grp=QS[i]['grp'], kind=QS[i]['kind'], task=QS[i]['task'], gt=x['gt'], nC=nC, ks=[ks[0], ks[-1]],
                       evk=[evk[0], evk[-1]], nsuffix=len(sid), role=role, sec_prefill_video=round(tpre, 1), sec_wait_cpu=round(tdec, 1),
                       **{f'lg{n}': R4(r['lg']) for n, r in zip('FCOQ', (rF, rC, rO, rQ))}, **{f'lens{n}': R4(r['lens']) for n, r in zip('FCOQ', (rF, rC, rO, rQ))})
            ntok = torch.bincount(kidF, minlength=nC + 1).cpu().numpy()
            np.savez_compressed(f'{NPZ}/{i}_full.npz', attF_last=rF['att']['last'].half().numpy(), attF_mean=rF['att']['mean'].half().numpy(), ntokF=ntok,
                                attC_last=rC['att']['last'].half().numpy(), attC_mean=rC['att']['mean'].half().numpy(),
                                ntokC=torch.bincount(kid_of(Sc), minlength=len(ks) + 1).cpu().numpy(),
                                resF=rF['res_last'].half().numpy(), resC=rC['res_last'].half().numpy(), resO=rO['res_last'].half().numpy(), resQ=rQ['res_last'].half().numpy())
            if role is not None:
                if role == 'control': nctl += 1
                row['sweep'] = sweep(sid, dict(F=(cache, mp), C=(cc, mpc)), rF, rC, rO, rQ)
            row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
            del rF, rC, rO, rQ, cc, co, Sc, So; torch.cuda.empty_cache()
        print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1),
              'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def run_count():
    CQ = {d['id']: d for d in json.load(open(f'{B}/analysis_rootcause/count_q.json'))}
    g = torch.Generator().manual_seed(0); RF = {}
    def dfeat(cache):
        out = []
        for i in LIN:
            Rm = cache.layers[i].recurrent_states[0].float()
            if i not in RF: RF[i] = (torch.randn(Rm.shape[0], Rm.shape[1], 8, generator=g).to(DEV), torch.randn(Rm.shape[0], Rm.shape[2], 8, generator=g).to(DEV))
            U, W = RF[i]; out.append(torch.einsum('hak,hab,hbl->hkl', U, Rm, W).reshape(-1))
        return torch.stack(out).half().cpu().numpy()
    for v in vids:
        qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
        if args.smoke: qs = qs[:args.smoke]
        if not qs: continue
        V = Vid(v)
        for i in qs:
            t1 = time.time(); x = QALL[i]; ks, evk = clipks(x, V.nC); Sc = build(V.frames(ks), ks, V.nC); assert Sc['post'] == post_q; sid = suffix(x, Sc['post'])
            n = len(ks); vis = np.zeros((n, len(FULL), 4096), np.float16); end = np.zeros_like(vis); ds = []
            def pc(k, cache, ch):
                vis[k] = torch.stack([ch[li][0] for li in FULL]).numpy(); end[k] = torch.stack([ch[li][1] for li in FULL]).numpy(); ds.append(dfeat(cache))
            cc, mpc = prefill(Sc, perchunk=pc)
            rC = apass(cc, mpc, sid, lens=True, att=dict(kid=kid_of(Sc), nseg=n + 1)); rQ = apass(cq, mpq, sid, lens=True)
            unit = np.zeros((len(FULL), 4096), np.float16); hd = CQ.get(i, {}).get('head') or QS[i].get('head')
            if hd:
                ids = torch.tensor(proc.tokenizer.encode(' ' + hd, add_special_tokens=False), device=DEV); ST['cap'] = {}
                with torch.no_grad(): lm(input_ids=ids[None], position_ids=torch.arange(len(ids), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=False)
                unit = torch.stack([ST['cap'][('block', li)].float().mean(0) for li in FULL]).half().cpu().numpy(); ST['cap'] = None
            np.savez_compressed(f'{NPZ}/{i}_count.npz', vis=vis, end=end, ds=np.stack(ds), unit=unit, ks=np.array(ks),
                                resC=rC['res_last'].half().numpy(), resQ=rQ['res_last'].half().numpy(),
                                attC_last=rC['att']['last'].half().numpy(), attC_mean=rC['att']['mean'].half().numpy())
            row = dict(id=i, video=v, grp=QS[i]['grp'], kind=QS[i]['kind'], gt=x['gt'], ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]], head=hd,
                       lgC=R4(rC['lg']), lgQ=R4(rQ['lg']), lensC=R4(rC['lens']), lensQ=R4(rQ['lens']), sec_q=round(time.time() - t1, 1))
            fo.write(json.dumps(row) + '\n'); fo.flush(); del cc, Sc; torch.cuda.empty_cache()
        print(v, len(qs), flush=True)
print('mode', args.mode, 'part', args.part, 'videos', len(vids), flush=True)
run_full() if args.mode == 'full' else run_count()
print('ALL_DONE', flush=True)
