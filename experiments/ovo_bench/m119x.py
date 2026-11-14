"""ovo-119: why does 'evidence alone at the front' give 120 on LVBench but 'evidence group(s) alone in place' 100? (lead, added AFTER the frozen
reading.) One job, N0 read path (ordinary single softmax), frozen write side (ovo-104 projector + ovo-118 arm L LoRA), LVBench 314, one read at a
time. Reads per question and option order:
 none  question only (position QMP+1);
 a     evidence 30-s segments UNMERGED (m117 rule: at most 8, evenly taken), written at the front slots 0.., question right after (= ovo-118 read);
 b     the same segments at their ORIGINAL slots (written at slot t), question after all T slots (distance only);
 c     evidence GROUPS of the 51-group rule (m104lib.groups_for; every member segment of a group that holds evidence), member segments written at
       consecutive front slots, K/V averaged within each group, question right after the last written slot (merging only);
 d     the same groups at their original slots, question after all T slots (= the cosine reference's 'evidence groups in place');
 b2/d2 as b / d but the question right after the LAST KEPT slot instead of after all slots.
Uses m119.py as a library (--mode lib)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
fo = f'{R19}/eval/POS_lvb.jsonl'; t0 = time.time(); cur = None; n = 0; nw = 0
done = {json.loads(l)['id'] for l in open(fo + '.part')} if os.path.exists(fo + '.part') else set()
with torch.no_grad(), open(fo + '.part', 'a') as f:
    for it in LVBI:
        if it['video'] != cur:
            cur = it['video']; z = np.load(f'{TL}/{cur}.npz'); sp = np.array(z['tiles'], float); W = z['tile'].astype(np.float32); T = len(W); soft = PROJW(torch.from_numpy(W).to(DEV)); memo = {}
            Ks = [write1(soft[t], t, True) for t in range(T)]; KO = {li: (torch.cat([e[li][0] for e in Ks]), torch.cat([e[li][1] for e in Ks])) for li in FULL}; G = groups_for(T); EM = merged(KO, G); del Ks
        if it['id'] in done: continue
        x = it['x']; ev = ev_of(it, dict(sp=sp)); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; mem = sorted(t for g in evg for t in G[g]); segs = sorted(int(a) for a in it['segs']); ns = len(segs); M = len(mem)
        so = PROJW(torch.from_numpy(it['Wo']).to(DEV)); Ea = catw([write1(so[j], j, True) for j in range(ns)])
        sg = torch.tensor(segs, device=DEV); Eb = flat({li: (KO[li][0][sg], KO[li][1][sg]) for li in FULL})
        def wr(t, slot):
            global nw
            if slot == t: return {li: (KO[li][0][t:t + 1], KO[li][1][t:t + 1]) for li in FULL}
            if (t, slot) not in memo: memo[(t, slot)] = write1(soft[t], slot, True); nw += 1
            return memo[(t, slot)]
        Kc = [wr(t, j) for j, t in enumerate(mem)]; KM = {li: (torch.cat([e[li][0] for e in Kc]), torch.cat([e[li][1] for e in Kc])) for li in FULL}; pos = {t: j for j, t in enumerate(mem)}; Ec = merged(KM, [[pos[t] for t in G[g]] for g in evg])
        idx = torch.tensor([g * GWS + r for g in evg for r in range(GWS)], device=DEV); Ed = {li: (EM[li][0][:, :, idx], EM[li][1][:, :, idx]) for li in FULL}
        R_ = dict(a=(Ea, QMP + GWS * ns), b=(Eb, QMP + GWS * T), c=(Ec, QMP + GWS * M), d=(Ed, QMP + GWS * T), b2=(Eb, QMP + GWS * (max(segs) + 1)), d2=(Ed, QMP + GWS * (max(mem) + 1))); LG = {}
        for k in range(4):
            LG[f'none@o{k}'] = read1('lvb', x, k, QMP)
            for w, (E, mp_) in R_.items(): LG[f'{w}@o{k}'] = read1('lvb', x, k, mp_, E, {})
        f.write(json.dumps(dict(kind='q', set='lvb', id=it['id'], video=cur, task=it['task'], gt=int(it['gt']), n_opt=4, T=int(T), n_ev_segs=len(ev), n_segs_a=ns, n_ev_groups=len(evg), n_members=M, max_group=max(len(G[g]) for g in evg), last_seg=int(max(segs)), last_member=int(max(mem)), lg=LG)) + '\n'); f.flush(); n += 1
        if n % 50 == 0: print('Q POS', n, round(time.time() - t0, 1), 'extra writes', nw, flush=True)
    f.write(json.dumps(dict(kind='meta', n=len(LVBI), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, extra_writes=nw)) + '\n')
os.replace(fo + '.part', fo); print('POS_DONE', len(LVBI), round(time.time() - t0, 1), flush=True)
