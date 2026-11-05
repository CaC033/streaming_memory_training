import numpy as np, glob, torch
# target profiles from spec_drift: fresh 2-min states (all marks) and carried 60-min states, per (gdn layer, head), sorted singular values
F, Lg, names = [], [], []
for f in sorted(glob.glob('results/spec_drift/*.npz')):
    z = np.load(f, allow_pickle=True); marks = list(z['marks']); fr = z['fresh'].astype(np.float32); full = z['full'].astype(np.float32)
    F.append(fr.mean(0)); Lg.append(full[marks.index(60)]); names.append(f.split('/')[-1][:-4])
torch.save(dict(names=names, fresh=torch.tensor(np.stack(F)), long=torch.tensor(np.stack(Lg))), 'results/spec_profiles.pt'); print('profiles', len(names), np.stack(F).shape)
s = open('lvb_fact.py').read()
s = s.replace("ap.add_argument('--no_full', action='store_true')", "ap.add_argument('--no_full', action='store_true'); ap.add_argument('--renorm', default='none')")
helpers = '''
PROF = torch.load('results/spec_profiles.pt'); GDN = [i for i in range(len(lm.layers)) if i not in FULL]
def targets(v):
    keep = [i for i, n in enumerate(PROF['names']) if n != v]
    return PROF['fresh'][keep].mean(0).to(DEV), PROF['long'][keep].mean(0).to(DEV)
def renorm(cache, mode, tf, tl):
    if mode == 'none': return
    for j, i in enumerate(GDN):
        L = cache.layers[i]; S = L.recurrent_states.float(); B, H = S.shape[:2]
        if mode == 'norm':
            fro = S.flatten(2).norm(dim=-1); tgt = tf[j].norm(dim=-1)[None]; L.recurrent_states = (S * (tgt / fro.clamp(min=1e-6))[..., None, None]).to(L.recurrent_states.dtype); continue
        U, sv, Vh = torch.linalg.svd(S, full_matrices=False); t = (tf if mode == 'fresh' else tl)[j][None]
        L.recurrent_states = (U @ torch.diag_embed(t.expand_as(sv)) @ Vh).to(L.recurrent_states.dtype)
donor = None
for v in vids:'''
s = s.replace('\nfor v in vids:', helpers, 1)
# apply after each chunk forward from the 2-min mark (chunk index >= 7)
s = s.replace("            a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)",
              "            a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)\n            if k >= 7: renorm(cache, args.renorm, TF, TL)")
s = s.replace("    t0 = time.time(); S, T, chunks = build_video(v)", "    TF, TL = targets(v); t0 = time.time(); S, T, chunks = build_video(v)")
old = s[s.index("            kv = [(torch.cat([cpu_kv[e][i][0]"):s.index("            for e in ev: S['VC'].pop(e, None)")]
new = '''            kv = [(torch.cat([cpu_kv[e][i][0] for e in ev], 2).to(DEV), torch.cat([cpu_kv[e][i][1] for e in ev], 2).to(DEV)) for i in range(len(FULL))]
            r['res']['window only'] = ask(S, cache, None, mp, q)
            r['res']['1 state + window + stored evidence KV'] = ask(S, cache, kv, mp, q)
            if donor is not None:
                cd = copy.deepcopy(cache); set_state(cd, donor)
                r['res']['D other-video state + window + stored evidence KV'] = ask(S, cd, kv, mp, q); del cd
            if args.renorm == 'none':
                p_last = maxpos(S, ev[-1]); c3 = copy.deepcopy(c0)
                for e in ev: c3 = fwd_pos(S, S['spans'][e][0], S['spans'][e][1], c3, [e], 0)
                r['res']['3 fresh state + no window + clean evidence KV'] = score(S, c3, p_last, q); del c3
            del kv
'''
s = s.replace(old, new)
s = s.replace("donor = None\nfor v in vids:", "for v in vids:", 1) if s.count('donor = None') > 1 else s
open('lvb_renorm.py', 'w').write(s); print('ok', s.count('renorm('), s.count('donor = None'))
