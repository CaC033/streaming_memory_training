"""ovo-128 evaluation (one read at a time; every read of a question in the same job).
--mode lvb: LVBench (ovo-51's 20 videos / 314 questions), stream / budget / prompt / scoring exactly as m127.py (ovo-127): the B1-like stream at
  the 8K budget with the 512-entry segment section carved; segment t's 10 entries written by a side forward from the stream state at the end of
  segment t with the LoRA on (write side = B2 projector + ovo-126 LoRA), merged into <= 51 groups; other video = next video of data/qsel51.json,
  segment t <- partner segment floor(t * n_partner / n_own). Reads per question, all 4 cyclic option orders:
    r0                       no section (detail store alone)
    c0.2:own / c0.2:other    separate softmax x constant gate 0.2 (= ovo-127's g0.2:N reads, the in-job reference)
    <G>:own / <G>:other      separate softmax x the trained gates G (--gates name=path[,name=path]; final, and best if different)
    masked_none, masked_<G>:own / other   detail store masked (prefix + recent window only), trained gates (diagnostic)
--mode val: the 20 validation streams precomputed by m128p.py (--val_dirs tag=dir[,tag=dir]: matched budget and 8K), the same reads with the
  training prompt (m106lib.qa_read letter scores), 4 cyclic option orders.
Checks (first video / stream of every job): gate 0 + section == no section, bitwise (3 questions x 4 orders)."""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='lvb'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r128/eval')
ap.add_argument('--gates', default='final=results/r128/train/final.pt'); ap.add_argument('--val_dirs', default='matched=results/r128/pre/val,k8=results/r128/pre/val8k'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m128lib import *
GS = {}
for kv in args.gates.split(','):
    nm, pth = kv.split('='); ck = torch.load(f'{B}/{pth}', map_location='cpu', weights_only=False); GS[nm] = dict(path=pth, step=ck.get('step'), g=ck['gate.g'].float())
GINFO = {nm: dict(path=GS[nm]['path'], step=GS[nm]['step'], gate=[[round(float(v), 5) for v in r_] for r_ in GS[nm]['g']]) for nm in GS}
assert bool((MG.GATE['g'] == 0).all()); print('GATES', json.dumps({nm: dict(path=GS[nm]['path'], step=GS[nm]['step'], absmax=round(float(GS[nm]['g'].abs().max()), 4), mean=round(float(GS[nm]['g'].mean()), 4)) for nm in GS}), 'gpu', GPU, flush=True)
def with_gate(g, fn):
    gate_set(g)
    try: return fn()
    finally: gate_set(0.0)
FIRST = [True]
if args.mode == 'val':
    DIRS = dict(kv.split('=') for kv in args.val_dirs.split(',')); VL = [s['target'] for s, p in val_streams()]; VL = [t for i, t in enumerate(VL) if i % args.nparts == args.part][:args.smoke or None]
    for tag, dir_ in DIRS.items():
        OD = f'{B}/{args.outdir}/val_{tag}'; os.makedirs(OD, exist_ok=True)
        for t in VL:
            if os.path.exists(f'{OD}/{t}.jsonl'): continue
            t0 = time.time(); d, cache, SEC = load_pre(f'{B}/{dir_}/{t}.pt'); mp = d['mp']; qs = d['qs']; LG = {q['id']: {} for q in qs}; SM = {}
            with torch.no_grad():
                R = lambda x, SE=None: rnd(sc_of(cache, mp, x, SE))
                for q in qs:
                    n = len(QF[q['id']]['options'])
                    for k in range(n):
                        x = mcq(QF[q['id']], k); L_ = LG[q['id']]; L_[f'r0@o{k}'] = R(x)
                        for s_ in ('own', 'other'): L_[f'c0.2:{s_}@o{k}'] = with_gate(0.2, lambda: R(x, SEC[s_]))
                        for nm in GS:
                            for s_ in ('own', 'other'): L_[f'{nm}:{s_}@o{k}'] = with_gate(GS[nm]['g'], lambda: R(x, SEC[s_]))
                if FIRST[0]:
                    ok = tot = 0
                    for q in qs[:3]:
                        for k in range(len(QF[q['id']]['options'])): ok += int(R(mcq(QF[q['id']], k), SEC['own']) == LG[q['id']][f'r0@o{k}']); tot += 1
                    SM = dict(gate0_section_equals_r0=f'{ok}/{tot}', **{'pass': ok == tot}); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
                set_kv(cache, masked_kv(cache, d['lay']))
                for q in qs:
                    for k in range(len(QF[q['id']]['options'])):
                        x = mcq(QF[q['id']], k); L_ = LG[q['id']]; L_[f'masked_none@o{k}'] = R(x)
                        for nm in GS:
                            for s_ in ('own', 'other'): L_[f'masked_{nm}:{s_}@o{k}'] = with_gate(GS[nm]['g'], lambda: R(x, SEC[s_]))
            rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], n=len(QF[q['id']]['options']), dist=q['dist'], ev_segs=q['ev_segs'], lg=LG[q['id']]) for q in qs]
            vrow = dict(kind='stream', target=t, tag=tag, bud=d.get('bud'), kept_share=d.get('kept_share'), tokens=d.get('tokens'), nC=d['nC'], nT=d['nT'], G=d['G'], smoke=SM, gates=GINFO, gpu=GPU, job=JOB, total=round(time.time() - t0, 1))
            with open(f'{OD}/{t}.jsonl.tmp', 'w') as fo:
                for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
            os.replace(f'{OD}/{t}.jsonl.tmp', f'{OD}/{t}.jsonl'); print('VALSTREAM', tag, t, 'q', len(qs), 'sec', vrow['total'], flush=True); del cache, SEC; torch.cuda.empty_cache()
    print('ALL_DONE128V', flush=True); sys.stdout.flush(); os._exit(0)
# ---------------- LVBench
proj, WS = load_write_side(); OD = f'{B}/{args.outdir}/lvb'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends); sp = np.array(T30, float)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32); io = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]
    with torch.no_grad(): SOFT = {s_: proj(torch.from_numpy(x_).to(DEV)) for s_, x_ in (('own', z['tile'].astype(np.float32)), ('other', Wu[io]))}
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; RAW = {key: [None] * nT for key in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for s_ in ('own', 'other'):
                with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[s_][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                RAW[s_][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1); del VCc
        G = groups_for(nT); nG = len(G)
        SEC = {key: sec_mean({li: torch.cat([RAW[key][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[key][t][li][1] for t in range(nT)]) for li in FULL}, G) for key in RAW}; del RAW
        SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
        t1 = time.time()
        for i in qs:
            L_ = LG[i]
            for k in range(4):
                L_[f'r0@o{k}'] = rd(cache, mp, SID[(i, k)])
                for s_ in ('own', 'other'): L_[f'c0.2:{s_}@o{k}'] = with_gate(0.2, lambda: rd(cache, mp, SID[(i, k)], *SEC[s_]))
                for nm in GS:
                    for s_ in ('own', 'other'): L_[f'{nm}:{s_}@o{k}'] = with_gate(GS[nm]['g'], lambda: rd(cache, mp, SID[(i, k)], *SEC[s_]))
        if FIRST[0]:
            ok = tot = 0
            for i in qs[:3]:
                for k in range(4): ok += int(rd(cache, mp, SID[(i, k)], *SEC['own']) == LG[i][f'r0@o{k}']); tot += 1
            SM = dict(gate0_section_equals_r0=f'{ok}/{tot}', **{'pass': ok == tot}); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        tim['reads_full'] = round(time.time() - t1, 1); t1 = time.time()
        set_kv(cache, masked_kv(cache, lay))
        for i in qs:
            for k in range(4):
                LG[i][f'masked_none@o{k}'] = rd(cache, mp, SID[(i, k)])
                for nm in GS:
                    for s_ in ('own', 'other'): LG[i][f'masked_{nm}:{s_}@o{k}'] = with_gate(GS[nm]['g'], lambda: rd(cache, mp, SID[(i, k)], *SEC[s_]))
        tim['reads_masked'] = round(time.time() - t1, 1)
    tot_tok = mp + 1 - P
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, G=nG, P=P, mp=mp, tokens=tot_tok, kept_share=round((lay[0]['old'] + lay[0]['rec']) / tot_tok, 4), sec=tim, budget=dict(carved=st['over_base_max']), smoke=SM, write=WS, gates=GINFO,
                lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(int(np.argmax(r['lg'][k + '@o0'])) == r['gt'] for r in rows) for k in ['r0', 'c0.2:own', 'c0.2:other'] + [f'{nm}:{s_}' for nm in GS for s_ in ('own', 'other')]}, flush=True)
    del S, cache, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE128E', flush=True); sys.stdout.flush(); os._exit(0)
