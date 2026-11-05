
import os, json, glob, random, itertools, numpy as np, torch, torch.nn.functional as F, pandas as pd
from collections import Counter, defaultdict
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
torch.manual_seed(0); DEV = 'cuda'
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
OUT = 'results/bf_err2'; os.makedirs(OUT, exist_ok=True)
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
VTOK = model.config.video_token_id; LAYERS = [0, 16]; CHUNKS = [16, 8]; R = 256
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
nx = np.concatenate([np.load(f)['emb'] for f in sorted(glob.glob('results/segemb/c16_part*.npz'))]).astype(np.float32)
lay_all = list(np.load(sorted(glob.glob('results/segemb/c16_part*.npz'))[0])['layers'])
MU = {L: torch.tensor(nx[:, lay_all.index(L)].mean(0), device=DEV) for L in LAYERS}
g = torch.Generator(device=DEV).manual_seed(0)
PK = {L: torch.randn(4096, R, device=DEV, generator=g) / 64 for L in LAYERS}; PV = {L: torch.randn(4096, R, device=DEV, generator=g) / 64 for L in LAYERS}
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
DATA = {C: dict(K={L: [] for L in LAYERS}, V={L: [] for L in LAYERS}, vid=[], seg=[], cov=[]) for C in CHUNKS}
for p in sorted(glob.glob(f'{BF}/videos/*/cam01/*.avi')):
    v = os.path.basename(p).replace('.avi', ''); vr = VideoReader(p, ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
    arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy(); T = len(arr)
    for C in CHUNKS:
        for k, c0 in enumerate(range(0, T, C)):
            c = list(range(c0, min(c0 + C, T))); c = c[:len(c) - len(c) % 2]
            if len(c) < max(2, C // 2): continue
            mv = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
            inp = proc(text=[tmpl], videos=[np.ascontiguousarray(arr[c])], video_metadata=[mv], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
            with torch.no_grad(): o = model.model(**inp, output_hidden_states=True, use_cache=False)
            m = inp['input_ids'][0] == VTOK
            for L in LAYERS:
                x = F.normalize(o.hidden_states[L][0][m].float() - MU[L], dim=-1)
                DATA[C]['K'][L].append(F.normalize(x @ PK[L], dim=-1)); DATA[C]['V'][L].append(x @ PV[L] * 8)
            t0s, t1s = c[0] * fps, (c[-1] + 1) * fps; cov = {}
            for a in LAB.get(v, []):
                ov = max(0, min(a['end'], t1s) - max(a['start'], t0s))
                if ov > 0: cov[a['label']] = cov.get(a['label'], 0) + ov
            DATA[C]['vid'].append(v); DATA[C]['seg'].append(k); DATA[C]['cov'].append(cov)
print('extracted', {C: len(DATA[C]['vid']) for C in CHUNKS}, flush=True)
torch.save({C: dict(K={L: [x.half().cpu() for x in DATA[C]['K'][L]] for L in LAYERS}, V={L: [x.half().cpu() for x in DATA[C]['V'][L]] for L in LAYERS}, vid=DATA[C]['vid'], seg=DATA[C]['seg'], cov=DATA[C]['cov']) for C in CHUNKS}, OUT + '/feats.pt')
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
TRP = {'P03', 'P04', 'P05', 'P06', 'P07', 'P08'}; LAM = 1.0
res = {}
for C in CHUNKS:
    Dd = DATA[C]; vid = np.array(Dd['vid']); seg = np.array(Dd['seg']); part = np.array([v.split('_')[0] for v in vid])
    act = np.array([max(c, key=c.get) if c else 'none' for c in Dd['cov']]); pur = np.array([max(c.values()) / sum(c.values()) if c else 0 for c in Dd['cov']])
    for L in LAYERS:
        Ks, Vs = Dd['K'][L], Dd['V'][L]
        GG = [k.T @ k for k in Ks]; CC = [v.T @ k for k, v in zip(Ks, Vs)]; VN = [float((v ** 2).sum()) for v in Vs]
        I = torch.eye(R, device=DEV)
        def W_of(G, Cm): return torch.linalg.solve(G + LAM * I, Cm.T).T     # ridge: W = C (G + lam I)^-1
        def err(W, b): return float(((Vs[b] - Ks[b] @ W.T) ** 2).sum()) / VN[b]
        # pair scores: error of b under a W fitted on a alone (symmetrised), lower = more similar
        def pair(a, b): return -0.5 * (err(W_of(GG[a], CC[a]), b) + err(W_of(GG[b], CC[b]), a))
        def run_err(idx, logsig, logalpha):
            items, lab = [], []
            for b in idx:
                if items:
                    e = torch.tensor([err(W_of(it['G'], it['C']), b) for it in items]); cnt = torch.tensor([float(it['n']) for it in items])
                    lg = torch.cat([torch.log(cnt) - e / np.exp(logsig), torch.tensor([logalpha - 1.0 / np.exp(logsig)])]); j = int(lg.argmax())
                else: j = 0
                if items and j < len(items): it = items[j]; it['G'] = it['G'] + GG[b]; it['C'] = it['C'] + CC[b]; it['n'] += 1; lab.append(j)
                else: items.append(dict(G=GG[b].clone(), C=CC[b].clone(), n=1)); lab.append(len(items) - 1)
            return lab
        def run_rel(idx, logsig, logalpha):
            items, lab = [], []; BG = None
            for b in idx:
                if items:
                    eb = err(W_of(BG['G'], BG['C']), b)
                    e = torch.tensor([err(it['W'], b) for it in items]) - eb; cnt = torch.tensor([float(it['n']) for it in items])
                    lg = torch.cat([torch.log(cnt) - e / np.exp(logsig), torch.tensor([logalpha])]); j = int(lg.argmax())
                else: j = 0
                if items and j < len(items):
                    it = items[j]; it['G'] = it['G'] + GG[b]; it['C'] = it['C'] + CC[b]; it['n'] += 1; it['W'] = W_of(it['G'], it['C']); lab.append(j)
                else: items.append(dict(G=GG[b].clone(), C=CC[b].clone(), n=1, W=W_of(GG[b], CC[b]))); lab.append(len(items) - 1)
                BG = dict(G=GG[b].clone(), C=CC[b].clone()) if BG is None else dict(G=BG['G'] + GG[b], C=BG['C'] + CC[b])
            return lab
        def run_cos(idx, th):
            mk = [F.normalize(k.mean(0), dim=0) for k in Ks]; keys, lab = [], []
            for b in idx:
                x = mk[b]
                if keys:
                    s = torch.stack([F.normalize(k, dim=0) @ x for k in keys]); j = int(s.argmax())
                    if float(s[j]) >= th: keys[j] = keys[j] + x; lab.append(j); continue
                keys.append(x.clone()); lab.append(len(keys) - 1)
            return lab
        def run_tok(idx, th):   # share of new tokens explained (max cosine of keys >= 0.8) by item tokens
            items, lab = [], []
            for b in idx:
                if items:
                    sc = [float(((Ks[b] @ torch.cat([Ks[a] for a in it]).T).max(1).values >= 0.8).float().mean()) for it in items]; j = int(np.argmax(sc))
                    if sc[j] >= th: items[j].append(b); lab.append(j); continue
                items.append([b]); lab.append(len(items) - 1)
            return lab
        rng = random.Random(1)
        def streams(parts, n, seed):
            rr = random.Random(seed); byv = defaultdict(list)
            for i in range(len(vid)):
                if part[i] in parts: byv[vid[i]].append(i)
            for v in byv: byv[v].sort(key=lambda i: seg[i])
            byp = defaultdict(list); [byp[v.split('_')[0]].append(v) for v, l in byv.items() if len(l) >= 2]
            ps = [p for p, l in byp.items() if len(l) >= 4]; out = []
            for _ in range(n):
                pick = rr.sample(byp[rr.choice(ps)], 4); visits = []
                for v in pick:
                    l = byv[v]; h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
                while True:
                    rr.shuffle(visits); pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
                    if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
                idx = [i for _, _, l in visits for i in l]; out.append((idx, [vid[i] for i in idx]))
            return out
        def videos(parts):
            byv = defaultdict(list)
            for i in range(len(vid)):
                if part[i] in parts: byv[vid[i]].append(i)
            return [(sorted(l, key=lambda i: seg[i]), [act[i] for i in sorted(l, key=lambda i: seg[i])]) for l in byv.values() if len(l) >= 3]
        trp = set(part) & TRP; tep = set(part) - TRP
        S_tr, S_te = streams(trp, 60, 1), streams(tep, 150, 2); V_tr, V_te = videos(trp), videos(tep)
        def ev(seqs, fn): return float(np.mean([ari(t, fn(i)) for i, t in seqs])), float(np.mean([len(set(fn(i))) for i, t in seqs]))
        out = {}
        for name, Str, Ste in [('interleaved dishes', S_tr, S_te), ('actions within one video', V_tr, V_te)]:
            rows = {}
            t = max(np.arange(0.3, 0.99, 0.05), key=lambda t: ev(Str, lambda i: run_cos(i, t))[0]); rows['cosine of means'] = ev(Ste, lambda i: run_cos(i, t)) + (float(t),)
            t = max(np.arange(0.1, 1.0, 0.1), key=lambda t: ev(Str, lambda i: run_tok(i, t))[0]); rows['share of tokens explained'] = ev(Ste, lambda i: run_tok(i, t)) + (float(t),)
            grid = [(ls, la) for ls in np.log([0.02, 0.05, 0.1, 0.2, 0.5]) for la in np.log([0.1, 0.5, 1, 2, 5])]
            grid2 = [(ls, la) for ls in np.log([0.003, 0.01, 0.02, 0.05]) for la in np.log([0.3, 1, 3, 10])]
            bp = max(grid2, key=lambda p: ev(Str, lambda i: run_rel(i, *p))[0]); rows['error relative to background + count prior'] = ev(Ste, lambda i: run_rel(i, *bp)) + (str(np.round(np.exp(bp), 3)),)
            print(C, L, name, 'true items %.1f' % np.mean([len(set(t)) for _, t in Ste]), flush=True)
            for k, (a, ni, th) in rows.items(): print('   %-38s ARI %.3f items %.1f  setting %s' % (k, a, ni, th), flush=True)
            out[name] = {k: dict(ari=a, items=ni, setting=th) for k, (a, ni, th) in rows.items()}
        ti = [i for i in range(len(vid)) if part[i] in tep]; pa, na, pdd, nd = [], [], [], []
        for a, b in itertools.combinations(ti, 2):
            if part[a] != part[b]: continue
            s = pair(a, b)
            if vid[a] == vid[b]:
                pdd.append(s)
                if abs(int(seg[a]) - int(seg[b])) > 1 and pur[a] >= 0.7 and pur[b] >= 0.7: (pa if act[a] == act[b] else na).append(s)
            else: nd.append(s)
        out['pair_auc_dish'] = float(auc(np.array(pdd), np.array(nd))); out['pair_auc_action'] = float(auc(np.array(pa), np.array(na)))
        print(C, L, 'reconstruction-error pair AUC: same vs other dish %.3f | same vs different action %.3f' % (out['pair_auc_dish'], out['pair_auc_action']), flush=True)
        res[f'c{C}_L{L}'] = out
json.dump(res, open(f'{OUT}/bf_err_rule.json', 'w'), indent=1); print('ALL_DONE')
