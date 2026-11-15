"""ovo-120 (no training): can 60-s WeMM segments go through the current projector + K/V LoRA? LVBench 314, evidence only, N0 read path (ordinary
single softmax; ovo-117/118 read), write side = projector results/r104/warm/final.pt + ovo-118 arm L LoRA, entries at the FRONT slots, question
right after the last written slot. All rows in this one job, one read at a time (m117 write1 / read1 via m119.py, snapshot results/r120/).
Windows = the 60-s windows [60w, 60w+60) of results/r108/enc/lvb_<video>.npz that overlap the evidence [ev_a, ev_b] (start <= ev_b and end > ev_a;
none -> nearest centre); more than 8 -> 8 taken evenly (np.linspace, rounded); the same windows in every row. halves(w) = 30-s segments 2w, 2w+1
of results/r101/r83v/v/<video>.npz that exist.
 q    question only
 a    the windows' 30-s segments, unmerged, slots 0.. (question after all of them)
 e    one 60-s WeMM vector per window -> projector + LoRA -> 10 entries at slot j
 f    K/V average of the window's 30-s segments, the segments written at the slots of row a (as the system's merge: written, then averaged)
 f2   as f but both halves written at the SAME slot j as row e (positions matched to e exactly), question after the windows' slots
 g    mean of the window's 30-s WeMM vectors -> projector + LoRA -> 10 entries at slot j
 h60  row e with the OTHER video's 60-s windows (next video of data/qsel51.json, window floor(w * n_other / n_own), same count)
 h30  row a with those windows' 30-s segments of the other video
 c    system-rule merged evidence groups at the front (ovo-119 layout row c: groups_for(T) groups that hold an evidence 30-s segment, members
      written at consecutive front slots, averaged within a group)
Reference without Qwen: WeMM cosine, option score = max over the kept vectors of cos(option text vector, segment vector) (a108 'K' rule), with
the windows' 30-s vectors and with their 60-s vectors. Projector statistics for 30-s / 60-s / averaged-30-s inputs of the 20 videos."""
import os, sys, json, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r120'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m119_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m119.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m119.py', '--mode', 'lib', '--out', 'results/r120']; __file__ = f'{HERE}/m119.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
fo = f'{OD}/eval/W60_lvb.jsonl'; t0 = time.time(); cur = None; n = 0; nw_ = 0; ST = dict(s30=[], s60=[], g=[], in30=[], in60=[], ing=[], cos60_halfmean=[], cos_halves=[])
def nrm(a): a = np.asarray(a, np.float32); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def load_v(v):
    z3 = np.load(f'{TL}/{v}.npz'); z6 = np.load(f'{B}/results/r108/enc/lvb_{v}.npz'); W30 = z3['tile'].astype(np.float32); W60 = z6['tile60'].astype(np.float32); sp30 = np.array(z3['tiles'], float); sp60 = np.array(z6['tiles60'], float)
    hv = [[t for t in (2 * w, 2 * w + 1) if t < len(W30)] for w in range(len(W60))]; assert all(sp30[h[0], 0] == sp60[w, 0] for w, h in enumerate(hv)) and len(W60) == (len(W30) + 1) // 2, v
    Wg = np.stack([W30[h].mean(0) for h in hv]); return dict(W30=W30, W60=W60, Wg=Wg, sp30=sp30, sp60=sp60, hv=hv, z3=z3)
done = {json.loads(l)['id'] for l in open(fo + '.part')} if os.path.exists(fo + '.part') else set()
with torch.no_grad(), open(fo + '.part', 'a') as f:
    for it in LVBI:
        if it['video'] != cur:
            cur = it['video']; V = load_v(cur); U = load_v(VALL[(VALL.index(cur) + 1) % len(VALL)]); memo = {}; G = groups_for(len(V['W30'])); qmap = {int(q): j for j, q in enumerate(V['z3']['qids'])}; TQO = V['z3']['tqo'].astype(np.float32)
            SOFT = {k: PROJW(torch.from_numpy(w).to(DEV)) for k, w in (('s30', V['W30']), ('s60', V['W60']), ('g', V['Wg']), ('u30', U['W30']), ('u60', U['W60']))}
            for k in ('s30', 's60', 'g'): ST[k].append(SOFT[k].float().cpu())
            ln = lambda w: torch.nn.functional.layer_norm(torch.from_numpy(w), (w.shape[1],)); ST['in30'].append(ln(V['W30'])); ST['in60'].append(ln(V['W60'])); ST['ing'].append(ln(V['Wg']))
            ST['cos60_halfmean'].append(torch.nn.functional.cosine_similarity(ln(V['W60']), ln(V['Wg']), dim=-1)); h2 = [h for h in V['hv'] if len(h) == 2]; ST['cos_halves'].append(torch.nn.functional.cosine_similarity(ln(V['W30'][[h[0] for h in h2]]), ln(V['W30'][[h[1] for h in h2]]), dim=-1))
        if it['id'] in done: continue
        def wr(kind, i, slot):
            global nw_
            if (kind, i, slot) not in memo: memo[(kind, i, slot)] = write1(SOFT[kind][i], slot, True); nw_ += 1
            return memo[(kind, i, slot)]
        def stk(Ks): return {li: (torch.cat([e[li][0] for e in Ks]), torch.cat([e[li][1] for e in Ks])) for li in FULL}
        x = it['x']; ea, eb = float(x['ev_a']), float(x['ev_b']); sp60 = V['sp60']; hit = np.where((sp60[:, 0] <= eb) & (sp60[:, 1] > ea))[0]
        if len(hit) == 0: hit = np.array([int(np.argmin(np.abs(sp60.mean(1) - (ea + eb) / 2)))])
        win = [int(w) for w in (hit if len(hit) <= 8 else [hit[int(round(u))] for u in np.linspace(0, len(hit) - 1, 8)])]; nwin = len(win); hv = V['hv']; segs = [t for w in win for t in hv[w]]; pos = {t: i for i, t in enumerate(segs)}
        wo = [min(int(w * len(U['W60']) / len(V['W60'])), len(U['W60']) - 1) for w in win]; segs_u = [t for w in wo for t in U['hv'][w]]
        R_ = {}; Ka = [wr('s30', t, i) for i, t in enumerate(segs)]; R_['a'] = (catw(Ka), QMP + GWS * len(segs)); R_['e'] = (catw([wr('s60', w, j) for j, w in enumerate(win)]), QMP + GWS * nwin)
        R_['f'] = (merged(stk(Ka), [[pos[t] for t in hv[w]] for w in win]), QMP + GWS * len(segs))
        K2 = [wr('s30', t, j) for j, w in enumerate(win) for t in hv[w]]; p2 = {}; i2 = 0
        for j, w in enumerate(win):
            p2[j] = list(range(i2, i2 + len(hv[w]))); i2 += len(hv[w])
        R_['f2'] = (merged(stk(K2), [p2[j] for j in range(nwin)]), QMP + GWS * nwin); R_['g'] = (catw([wr('g', w, j) for j, w in enumerate(win)]), QMP + GWS * nwin)
        R_['h60'] = (catw([wr('u60', w, j) for j, w in enumerate(wo)]), QMP + GWS * nwin); R_['h30'] = (catw([wr('u30', t, i) for i, t in enumerate(segs_u)]), QMP + GWS * len(segs_u))
        ev = ev_of(it, dict(sp=V['sp30'])); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; mem = sorted(t for g in evg for t in G[g]); pm = {t: j for j, t in enumerate(mem)}
        R_['c'] = (merged(stk([wr('s30', t, j) for j, t in enumerate(mem)]), [[pm[t] for t in G[g]] for g in evg]), QMP + GWS * len(mem)); LG = {}
        for k in range(4):
            LG[f'q@o{k}'] = read1('lvb', x, k, QMP)
            for w_, (E, mp_) in R_.items(): LG[f'{w_}@o{k}'] = read1('lvb', x, k, mp_, E, {})
        O = nrm(TQO[qmap[int(it['id'])]]); c30 = (nrm(V['W30'][segs]) @ O.T).max(0); c60 = (nrm(V['W60'][win]) @ O.T).max(0); cg = (nrm(V['Wg'][win]) @ O.T).max(0)
        f.write(json.dumps(dict(kind='q', id=it['id'], video=cur, task=it['task'], gt=int(it['gt']), n_opt=4, n_win=nwin, n_win_all=int(len(hit)), n_seg30=len(segs), win=win, n_ev_groups=len(evg), n_members=len(mem), lg=LG,
                               cos30=[round(float(v), 5) for v in c30], cos60=[round(float(v), 5) for v in c60], cosg=[round(float(v), 5) for v in cg])) + '\n'); f.flush(); n += 1
        if n % 50 == 0: print('Q W60', n, round(time.time() - t0, 1), 'writes', nw_, flush=True)
    f.write(json.dumps(dict(kind='meta', n=len(LVBI), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, writes=nw_)) + '\n')
os.replace(fo + '.part', fo)
def pst(xs):
    A_ = torch.cat(xs).float(); mu = A_.mean(0, keepdim=True); return dict(n=int(len(A_)), rms=float(A_.pow(2).mean(-1).sqrt().mean()), common=float((mu.pow(2).sum(-1) / A_.pow(2).sum(-1).mean(0)).mean()), mu=mu[0])
P30, P60, PG = pst(ST['s30']), pst(ST['s60']), pst(ST['g']); cs = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)); i30, i60, ig = torch.cat(ST['in30']), torch.cat(ST['in60']), torch.cat(ST['ing']); m30 = i30.mean(0)
PS = dict(vis_rms_scale=float(PROJW.scale), out={k: dict(n=p['n'], token_rms=round(p['rms'], 4), shared_direction_share=round(p['common'], 4)) for k, p in (('30s', P30), ('60s', P60), ('mean_of_two_30s', PG))},
          out_mean_cos=dict(s60_vs_30=round(cs(P60['mu'], P30['mu']), 4), g_vs_30=round(cs(PG['mu'], P30['mu']), 4)),
          out_rel_dist_from_30s_mean={k: round(float(((torch.cat(ST[kk]).float() - P30['mu']).flatten(1).norm(dim=1) / P30['mu'].flatten().norm()).mean()), 4) for k, kk in (('30s', 's30'), ('60s', 's60'), ('mean_of_two_30s', 'g'))},
          inp=dict(cos_to_30s_mean={k: round(float(torch.nn.functional.cosine_similarity(v, m30[None], dim=-1).mean()), 4) for k, v in (('30s', i30), ('60s', i60), ('mean_of_two_30s', ig))}, cos_60s_vs_mean_of_its_halves=round(float(torch.cat(ST['cos60_halfmean']).mean()), 4), cos_between_the_two_halves=round(float(torch.cat(ST['cos_halves']).mean()), 4),
                   raw_norm={k: round(float(np.mean([np.linalg.norm(w, axis=-1).mean() for w in ws])), 4) for k, ws in (('30s', [load_v(v)['W30'] for v in VALL[:3]]), ('60s', [load_v(v)['W60'] for v in VALL[:3]]))}), gpu=GPU, job=JOB)
json.dump(PS, open(f'{OD}/proj_stats.json', 'w'), indent=1); print('PSTATS', json.dumps(PS), flush=True); print('W60_DONE', len(LVBI), round(time.time() - t0, 1), flush=True)
