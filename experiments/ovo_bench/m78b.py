"""ovo-78 phase 2: probe reads (GPU, no video). For every question: prefix KV + prefix DeltaNet state of its own video (saved in
phase 1) + the condition's entries in the 8 full layers; question suffix at the video's end position. Saves answer scores and
option-token mean block outputs. Conditions: null; {ph,cap}{8,32}_{own,same,oth}; {fine,fx}{8,32}_{own,same} (fx = top-k segment tokens the fine path did NOT keep = what extra fine bytes would add).
  same = same-video control segment; oth = own-evidence segment of the question with the same rank in the next video (sorted),
  keys re-rotated so the entries sit at this question's own-segment positions. Phase-1 reads B / full_own / full_ctrl / s4 copied."""
import os, sys, json, time, glob, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--p1', required=True); ap.add_argument('--out', required=True)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m78lib import *
import torch, numpy as np
os.makedirs(args.out, exist_ok=True); t0 = time.time()
D = {os.path.basename(f)[:-3]: torch.load(f, weights_only=False) for f in sorted(glob.glob(f'{args.p1}/*.pt'))}
VS = sorted(D); NEXT = {v: VS[(i + 1) % len(VS)] for i, v in enumerate(VS)}
print('videos', len(VS), 'load s', round(time.time() - t0, 1), flush=True)
CONDS = ['null'] + [f'{t}{k}_{s}' for t in ('ph', 'cap') for s in ('own', 'same', 'oth') for k in (8, 32)] + [f'{f}{k}_{s}' for f in ('fine', 'fx') for s in ('own', 'same') for k in (8, 32)]
d0 = D[VS[0]]
c0r = lm(inputs_embeds=model.get_input_embeddings()(d0['pre_ids'].to(DEV)[None]), position_ids=d0['pre_pos'].to(DEV), use_cache=True).past_key_values
print('prefix recompute vs saved, layer 3 max|dK|', float((c0r.layers[FULL[0]].keys.cpu().float() - d0['c0K'][FULL[0]].float()).abs().max()), flush=True)
def entries(v, i, cond):
    if cond == 'null': return None
    tk, src = cond.split('_'); typ = tk.rstrip('0123456789'); k = int(tk[len(typ):]); dv = D[v]; qi = dv['q'][i]
    if src in ('own', 'same'):
        s = dv['segs'][qi['own' if src == 'own' else 'ctrl']]
        return {li: (s[typ + 'K'][li][:, :, :k], s[typ + 'V'][li][:, :, :k]) for li in FULL}, None
    v2 = NEXT[v]; qs = sorted(dv['q']); qs2 = sorted(D[v2]['q']); r = qs.index(i)
    j = qs2[(r + (1 if v2 == v else 0)) % len(qs2)]; s2 = D[v2]['segs'][D[v2]['q'][j]['own']]; s1 = dv['segs'][qi['own']]
    p0 = 'php0' if typ == 'ph' else 'capp0'; delta = int(s1[p0]) - int(s2[p0])
    E = {li: (rot_keys(s2[typ + 'K'][li][:, :, :k].to(DEV), torch.full((3, k), delta, device=DEV)), s2[typ + 'V'][li][:, :, :k]) for li in FULL}
    return E, (v2, j, delta)
chk = []
for v in VS:
    dv = D[v]; qs = sorted(dv['q']); t1 = time.time()
    set_kv(c0r, {li: (dv['c0K'][li].to(DEV), dv['c0V'][li].to(DEV)) for li in FULL}); set_lin(c0r, {i: (r.to(DEV), c.to(DEV)) for i, (r, c) in dv['c0lin'].items()})
    LG = np.zeros((len(qs), len(CONDS) + 3, 4), np.float32); OPT = np.zeros((len(qs), len(CONDS) + 3, len(HL), 4, 4096), np.float16); OTH = []
    for a, i in enumerate(qs):
        qi = dv['q'][i]; sid = torch.tensor(qi['sid'], device=DEV); tsp = qi['tsp']
        for b, cond in enumerate(CONDS):
            E = entries(v, i, cond)
            if E is not None: E, info = E
            else: info = None
            lg, opt = prefix_read(c0r, E, dv['mp'], sid, tsp); LG[a, b] = lg.numpy(); OPT[a, b] = opt.numpy()
            if info is not None and cond == 'ph32_oth': OTH.append([info[0], int(info[1]), info[2]])
            if cond == 'ph32_own' and 'chk_ph32_own' in qi: chk.append(float((lg - qi['chk_ph32_own']).abs().max()))
        for b, (nm, key) in enumerate((('B', 'B'), ('full_own', 'full_own'), ('full_same', 'full_ctrl'))):
            if key == 'B': lg, opt = qi['B_lg'], qi['B_opt']
            else: lg, opt = qi[key]
            LG[a, len(CONDS) + b] = lg.numpy(); OPT[a, len(CONDS) + b] = opt.numpy()
    S4N = sorted(dv['q'][qs[0]]['s4']); S4 = np.array([[dv['q'][i]['s4'][n].numpy() for n in S4N] for i in qs], np.float32)
    segown = np.array([[dv['segs'][dv['q'][i]['own']]['s0'], dv['segs'][dv['q'][i]['own']]['s1']] for i in qs])
    segctl = np.array([[dv['segs'][dv['q'][i]['ctrl']]['s0'], dv['segs'][dv['q'][i]['ctrl']]['s1']] for i in qs])
    np.savez(f'{args.out}/{v}.npz', ids=np.array(qs), video=np.array([v] * len(qs)), gt=np.array([dv['q'][i]['gt'] for i in qs]),
             ev=np.array([dv['q'][i]['ev'] for i in qs]), conds=np.array(CONDS + ['B', 'full_own', 'full_same']), lg=LG, opt=OPT, s4n=np.array(S4N), s4=S4,
             segown=segown, segctl=segctl, ctrl_clear=np.array([dv['q'][i]['ctrl_clear_of_evidence'] for i in qs]), oth_v=np.array([o[0] for o in OTH]), oth_q=np.array([o[1] for o in OTH]), oth_delta=np.array([o[2] for o in OTH]), nC=dv['nC'])
    print(v, 'q', len(qs), 'sec', round(time.time() - t1, 1), flush=True)
print('CHECK phase1 vs phase2 ph32_own read max|dlg|', chk, flush=True)
print('ALL_DONE', round(time.time() - t0, 1), flush=True)
