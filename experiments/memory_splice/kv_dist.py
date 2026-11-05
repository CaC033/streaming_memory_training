"""Do merged keys leave the distribution of real keys? For 6 LVBench videos (results/cdata), per full-attention layer and kv head:
norm of real keys vs merged keys (group mean, trained 5a/5b builders, near-duplicate merges at cos>=0.9 / 0.8), cosine to the nearest real key
(excluding itself), and question-query logits (q.k/16) against each set."""
import glob, json, math, numpy as np, torch, torch.nn.functional as F, importlib.util
DEV = 'cuda'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]
def load_defs(p):
    spec = importlib.util.spec_from_file_location(p, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
d1, d2 = load_defs('lvb_ctrain_defs.py'), load_defs('lvb_ctrain2_defs.py')
folds = json.load(open('results/lab3_folds.json'))['folds']; fold_of = {v: i for i, f in enumerate(folds) for v in f}
vids = sorted(glob.glob('results/cdata/*.pt'))[:6]; rows = []
def stats(name, Kset, Kref, Qq, li, h):
    n = Kset.norm(dim=-1); cn = F.normalize(Kset.float(), dim=-1) @ F.normalize(Kref.float(), dim=-1).T
    if Kset is Kref: cn.fill_diagonal_(-2)
    nn_ = cn.max(1).values; lg = (Qq.float() @ Kset.float().T) / 16.0
    rows.append(dict(set=name, layer=li, head=h, norm=float(n.mean()), nearest_real_cos=float(nn_.mean()), logit_mean=float(lg.mean()), logit_p99=float(lg.quantile(0.99)) if lg.numel() < 1.6e7 else float(lg.flatten()[torch.randperm(lg.numel(), device=DEV)[:1000000]].quantile(0.99))))
def near_dup(K, V, th):
    """greedy merge of near-duplicates: process in order, join the first existing representative with cos >= th (running mean)"""
    Kn = F.normalize(K.float(), dim=-1); reps = []; sums = []; cnt = []
    R = torch.zeros(0, K.shape[1], device=DEV)
    for i0 in range(0, len(K), 2048):
        for j in range(i0, min(i0 + 2048, len(K))):
            if len(reps):
                s = R @ Kn[j]; m = int(s.argmax())
                if float(s[m]) >= th: sums[m] += K[j].float(); cnt[m] += 1; continue
            reps.append(j); sums.append(K[j].float().clone()); cnt.append(1); R = torch.cat([R, Kn[j:j + 1]])
    return torch.stack([s / c for s, c in zip(sums, cnt)]), torch.tensor(cnt)
for p in vids:
    rec = torch.load(p, weights_only=False); v = rec['video']; fb = fold_of[v]
    b1 = d1.Builder().to(DEV); b1.load_state_dict(torch.load(f'results/cbuilder_fold{fb}.pt', weights_only=False)); b2 = d2.Builder().to(DEV); b2.load_state_dict(torch.load(f'results/cbuilder2_fold{fb}.pt', weights_only=False))
    grp = rec['grp_fixed'].to(DEV); cnt = rec['count_fixed'].to(DEV)
    for i, li in enumerate(FULL):
        L = rec['layers'][li]; K = L['K'].to(DEV); V = L['V'].to(DEV); nq = L['n_question_q']; Qq = L['Q'][:, -nq:].to(DEV) if nq else L['Q'][:, :512].to(DEV)
        with torch.no_grad():
            k1, _, _ = b1.coarse(i, K, V, grp, cnt); k2, _, _, valid2, _ = b2.coarse(i, K, V, grp, cnt)
            G = int(cnt.numel()); gm = torch.zeros(K.shape[0], G, K.shape[2], device=DEV).index_add_(1, grp, K.float()) / torch.bincount(grp, minlength=G).clamp(min=1).view(1, G, 1)
            for h in range(K.shape[0]):
                Qh = Qq[h * 4:(h + 1) * 4].reshape(-1, Qq.shape[-1]); sub = torch.randperm(K.shape[1], device=DEV)[:6000]; Kr = K[h][sub]
                stats('real keys', Kr, Kr, Qh, li, h)
                stats('group mean (fixed 8-chunk groups)', gm[h][torch.bincount(grp, minlength=G) > 0], Kr, Qh, li, h)
                stats('merged, 5a trained (with mass scaling)', k1[h], Kr, Qh, li, h)
                stats('merged, 5b trained', k2[h][valid2], Kr, Qh, li, h)
                for th in [0.9, 0.8]:
                    km, c_ = near_dup(Kr[:3000], None, th); mm = km[(c_ >= 2).to(DEV)]
                    if len(mm): stats(f'near-duplicate merge cos>={th}, merged clusters only', mm, Kr[3000:], Qh, li, h)
                    rows[-1]['tokens_after_merge_per_3000'] = len(km)
    print(v, flush=True)
import pandas as pd
df = pd.DataFrame(rows); df['set'] = df['set'].str.replace(r' \(reps \d+/3000\)', '', regex=True)
s = df.groupby('set')[['norm', 'nearest_real_cos', 'logit_mean', 'logit_p99', 'tokens_after_merge_per_3000']].mean().round(3); print(s.to_string())
s.to_csv('results/kv_dist_summary.csv'); print('ALL_DONE')
