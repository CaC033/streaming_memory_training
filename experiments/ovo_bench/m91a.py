"""ovo-91 Part 1: do segment representations collapse? LVBench ovo-51 20 videos, ovo-83 30-s tile WeMM vectors (results/r83/v).
Projectors: ovo-85 abl_distill (untrained, m=8 and its m=1 head average), ovo-90 trained m=8 (c100_m8) and m=1 (c100_m1).
Representations per tile: WeMM vector; soft tokens (m x 4096); K and V of the m tokens at the 8 full-attention layers after the isolated
Qwen pass (stream prompt prefix + m tokens, positions P..P+m-1, NOT rotated, so position adds nothing).
Stats: between-segment variance / mean squared norm (global mean; and per-video mean), mean pairwise cosine same video / across videos.
Identification (as ovo-87, nearest neighbour by cosine): query = the same pipeline applied to a second view of the tile (mean of the tile's
per-second WeMM vectors, results/r83 'sec'); candidates = all tiles of the same video + all tiles of the next video in qsel51 order;
hit = own tile / other tile of the same video / other video."""
import os, sys, json, time
sys.argv = [sys.argv[0]]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
OD = f'{B}/results/r91'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
def ldt(p, m):
    ck = torch.load(f'{B}/{p}', map_location='cpu'); pj = Proj(float(ck['VIS_RMS']), m).to(DEV); pj.load_state_dict({k: v.float() for k, v in ck['proj'].items()}); pj.eval(); assert int(ck['m']) == m; return pj
PJ = {'untrained_m8': load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8), 'untrained_m1': load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 1),
      'trained_m8': ldt('results/r90/runs/c100_m8/final.pt', 8), 'trained_m1': ldt('results/r90/runs/c100_m1/final.pt', 1)}
for p in PJ.values(): p.eval()
fr = np.zeros((2, 448, 448, 3), np.uint8); Bc = build_inp(fr, [0], 1); S = build_gpu(Bc); P = S['P']; pre = S['ids'][:P]
print('prefix P', P, repr(proc.tokenizer.decode(pre.tolist())), flush=True)
W, Q, VID = [], [], []
for v in VALL:
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = z['tiles']; sec = z['sec'].astype(np.float32); til = z['tile'].astype(np.float32)
    for t, (a_, b_) in enumerate(T):
        if b_ > len(sec): continue
        W.append(til[t]); Q.append(sec[a_:b_].mean(0)); VID.append(v)
W = np.stack(W); Q = np.stack(Q); VID = np.array(VID); N = len(W); print('tiles', N, flush=True)
@torch.no_grad()
def reps(pj, X):
    out = {'soft': [], **{f'K{li}': [] for li in FULL}, **{f'V{li}': [] for li in FULL}}
    for i in range(0, len(X), 64):
        soft = pj(torch.from_numpy(X[i:i + 64]).to(DEV)); n = soft.shape[0]
        kv = iso_kv(soft, pre, torch.zeros(n, device=DEV, dtype=torch.long), shift=torch.zeros(n, device=DEV, dtype=torch.long))
        out['soft'].append(soft.reshape(n, -1).float().cpu())
        for li in FULL:
            out[f'K{li}'].append(kv[li][0].reshape(n, -1).float().cpu()); out[f'V{li}'].append(kv[li][1].reshape(n, -1).float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}
def stats(X):
    X = X.double(); n2 = X.pow(2).sum(1).mean(); g = (X - X.mean(0)).pow(2).sum(1).mean() / n2
    wv = sum((X[VID == v] - X[VID == v].mean(0)).pow(2).sum(1).sum() for v in VALL) / len(X) / n2
    Xn = X / X.norm(dim=1, keepdim=True); tot = Xn.sum(0); same_num = 0.0; same_den = 0; sv = 0.0
    for v in VALL:
        s = Xn[VID == v].sum(0); nv = int((VID == v).sum()); same_num += float(s @ s) - nv; same_den += nv * (nv - 1); sv += float(s @ s)
    cross = (float(tot @ tot) - sv) / (len(X) ** 2 - sum(int((VID == v).sum()) ** 2 for v in VALL))
    return dict(var_global=round(float(g), 4), var_within_video=round(float(wv), 4), cos_same_video=round(same_num / same_den, 4), cos_across_videos=round(cross, 4))
def ident(Xc, Xq):
    Xc = Xc / Xc.norm(dim=1, keepdim=True); Xq = Xq / Xq.norm(dim=1, keepdim=True); hit = {'own': 0, 'same_video': 0, 'other_video': 0}; rnd = []
    idx = np.arange(len(VID))
    for j, v in enumerate(VALL):
        u = VALL[(j + 1) % len(VALL)]; cand = np.concatenate([idx[VID == v], idx[VID == u]]); C = Xc[cand]
        for i in idx[VID == v]:
            k = cand[int(torch.argmax(C @ Xq[i]))]
            hit['own' if k == i else ('same_video' if VID[k] == v else 'other_video')] += 1
            rnd.append(1.0 / len(cand))
    return {k: round(h / N, 4) for k, h in hit.items()} | {'random_own': round(float(np.mean(rnd)), 4)}
res = {'n_tiles': N, 'P': P, 'wemm': dict(stats=stats(torch.from_numpy(W)), ident=ident(torch.from_numpy(W), torch.from_numpy(Q)))}
t0 = time.time()
for nm, pj in PJ.items():
    Rc = reps(pj, W); Rq = reps(pj, Q); res[nm] = {}
    for k in Rc: res[nm][k] = dict(stats=stats(Rc[k]), ident=ident(Rc[k], Rq[k]))
    print(nm, 'soft', res[nm]['soft'], 'K3', res[nm]['K3'], 'V31', res[nm]['V31'], round(time.time() - t0), flush=True)
    del Rc, Rq
json.dump(res, open(f'{OD}/part1.json', 'w'), indent=1); print('ALL_DONE', flush=True)
