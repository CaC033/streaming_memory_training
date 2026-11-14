"""ovo-119 reference read added AFTER the frozen reading (lead 2026-11-15): address by WeMM cosine, content read by Qwen. Not a trained arm.
Read path = N0 (ordinary single softmax; write side = ovo-104 projector + ovo-118 arm L LoRA; segments written one by one at their own slots;
the question after all slots, exactly as the all-groups read). Only the selected groups' entries are kept in the softmax (at their original
slots). Selection score = cosine between the WeMM question-text vector (results/r111/text 'tq', LVBench results/r101/r83v 'tq': the vectors of
the probe's P3 cosine row) and each group's mean WeMM segment vector. Reads per question and option order: none (question only), own (all
groups), top1 / top3 / top5 (top-k groups of the own video by cosine), rnd1 / rnd3 / rnd5 (k groups of the own video at random, seeded per
question), oth1 / oth3 / oth5 (top-k by the same cosine among the OTHER video's groups, read from the other video's K/V), evg (the evidence
group(s) at their original slots: what perfect addressing would give under this convention). Uses m119.py as a library (--mode lib)."""
import os, sys, json, argparse
apr = argparse.ArgumentParser(); apr.add_argument('--set', default='lvb'); AR = apr.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
S_ = AR.set; items = LVBI if S_ == 'lvb' else VALI; fo = f'{R19}/eval/REF_{S_}.jsonl'; t0 = time.time(); cur = None; ctx = None; TXT = {}; n = 0
def nrm(a): a = np.asarray(a, np.float32); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def tq_of(it):
    if S_ == 'lvb':
        if it['video'] not in TXT: z = np.load(f"{TL}/{it['video']}.npz"); TXT[it['video']] = ({int(q): j for j, q in enumerate(z['qids'])}, z['tq'].astype(np.float32))
        m, t = TXT[it['video']]; return t[m[int(it['id'])]]
    st = it['x']['stem']
    if st not in TXT: z = np.load(f'{B}/results/r111/text/{st}.npz'); TXT[st] = ({str(i): j for j, i in enumerate(z['ids'])}, z['tq'].astype(np.float32))
    m, t = TXT[st]; return t[m[it['id']]]
def sub(E, gs):
    idx = torch.tensor([g * GWS + r for g in sorted(gs) for r in range(GWS)], device=DEV); return {li: (E[li][0][:, :, idx], E[li][1][:, :, idx]) for li in FULL}
done = {json.loads(l)['id'] for l in open(fo + '.part')} if os.path.exists(fo + '.part') else set()
with torch.no_grad(), open(fo + '.part', 'a') as f:
    for it in items:
        if it['video'] != cur:
            del ctx; torch.cuda.empty_cache(); cur = it['video']; ctx = lvb_ctx(cur) if S_ == 'lvb' else val_ctx(cur); G = ctx['G']; W = ctx['W']
            if S_ == 'lvb': u = VALL[(VALL.index(cur) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
            else: Wu = W_of(BYV[BYV[cur]['partner']])
            io = [min(int(t * len(Wu) / len(W)), len(Wu) - 1) for t in range(len(W))]; GO = nrm(np.stack([W[g].mean(0) for g in G])); GX = nrm(np.stack([Wu[io][g].mean(0) for g in G]))
        if it['id'] in done: continue
        x = it['x']; nopt = it['n_opt']; T = ctx['T']; mp = QMP + GWS * T; ev = ev_of(it, ctx); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; q = nrm(tq_of(it)); so = GO @ q; sx = GX @ q; oo = np.argsort(-so); ox = np.argsort(-sx)
        rng = random.Random(f"{it['id']}_ref"); perm = list(range(len(G))); rng.shuffle(perm); Eo = ctx['secs']['own']; Ex = ctx['secs']['other']; SEL = {}
        for k in (1, 3, 5): SEL[f'top{k}'] = (Eo, [int(g) for g in oo[:k]]); SEL[f'rnd{k}'] = (Eo, perm[:k]); SEL[f'oth{k}'] = (Ex, [int(g) for g in ox[:k]])
        SEL['evg'] = (Eo, evg); LG = {}
        for k_ in range(nopt):
            LG[f'none@o{k_}'] = read1(S_, x, k_, QMP); LG[f'own@o{k_}'] = read1(S_, x, k_, mp, Eo, {})
            for w, (E, gs) in SEL.items(): LG[f'{w}@o{k_}'] = read1(S_, x, k_, mp, sub(E, gs), {})
        f.write(json.dumps(dict(kind='q', set=S_, id=it['id'], video=it['video'], stem=it.get('stem', it['video']), task=it['task'], gt=int(it['gt']), n_opt=int(nopt), T=int(T), n_groups=len(G), ev_groups=evg, sel={w: gs for w, (E, gs) in SEL.items()},
                           rank_ev=int(min(int(np.where(oo == g)[0][0]) for g in evg) + 1), lg=LG)) + '\n'); f.flush(); n += 1
        if n % 50 == 0: print('Q REF', S_, n, round(time.time() - t0, 1), flush=True)
    f.write(json.dumps(dict(kind='meta', set=S_, n=len(items), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB)) + '\n')
os.replace(fo + '.part', fo); print('REF_DONE', S_, len(items), round(time.time() - t0, 1), flush=True)
