"""ovo-07 step 1, offline part: low-rank KV codec error on the detail-store-A caches dumped by dump_kv.py.
Codec (per full-attention layer, per KV head, K before RoPE and V separately): x ~ mu + B c, B = top-r eigenvectors of the token
covariance, c = B^T (x - mu) stored as int8 with one fp16 absmax scale per (token, layer, head, K or V). The codec residual
(decoded - original, before RoPE) is rotated with RoPE at the token's position and added to the cached K (RoPE is linear, so this
equals re-rotating the decoded K, without the fp32-vs-bf16 rotation mismatch); decoded K and V are cast to bf16 as a cache would hold them.
All covariances exclude the template prefix (14 tokens incl. the attention sink; never compressed) and are token-weighted.
Bases:
  global_loo  fixed: covariance of every streamed token of the OTHER dumped videos (leave this video out)
  online4     this video, one pass in stream order: running covariance (exact streaming PCA); at most 4 snapshots, taken after
              8, 64, 512 and 4096 chunks; a token is encoded when it leaves the 1,024-token recent window, with the latest snapshot
              that exists at that moment (snapshot chunk count <= eviction chunk + 1). PRE-REGISTERED primary online condition.
  online_all  same, a new snapshot at every saved checkpoint (8, 16, 32, ... and every 120 chunks): upper end of the online family
  self_full   this video's covariance over the whole stream (not causal for early tokens; reference)
  store_fit   covariance of the compressed tokens themselves (not causal; reference)
  *_f         same basis, float coefficients (no int8), to separate low-rank error from quantisation error
  int8_full   no basis: 256-d int8 with per-token absmax scale (quantisation-only reference; 2x smaller than bf16, not 8x)
  int4_full   no basis: 256-d 4-bit (levels -7..7), one fp16 absmax scale per 64-dim group (136 B per vector, same bytes as an
              r = 128 int8 code; secondary reference added after the smoke run)
  identity    decoded = original (must give ~0: checks the injection path)
  drop        compressed tokens removed from the cache (how large an error 'losing them' is; KL not defined)
Settings: all_store = every store entry (kinds 1 and 4) compressed, sink + recent window full precision (PRE-REGISTERED primary);
          card3 = sink + recent + the top-score store entries up to 4,096 tokens full precision, the rest compressed.
Queries: q_all = every prompt token of every real question (scoring pass), keys = cache only (PRE-REGISTERED primary);
  q_self = the same queries, keys = cache + the question's own earlier tokens (causal; this is the attention the model computes);
  q_last = last prompt token only (cache keys); chunk = all tokens of the last 4 chunks attending to the final cache (not causal for
  the 3 later chunks; secondary).
Metrics per layer: rel = ||o' - o|| / ||o|| per query token (o = pre-gate attention output, 16 heads concatenated), mean over query
tokens; kl = KL(p || p') per head and query token, mean; recK / recV = relative reconstruction error of the compressed tokens.
"""
import os, sys, json, glob, math, argparse, collections
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True)
ap.add_argument('--r', type=int, default=64)
ap.add_argument('--snaps', default='8,64,512,4096')
ap.add_argument('--full_budget', type=int, default=4096)
ap.add_argument('--out', required=True)
ap.add_argument('--conds', default='', help='comma list; default = all')
args = ap.parse_args()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
tcfg = AutoConfig.from_pretrained(MODEL).text_config
rope = Qwen3_5TextRotaryEmbedding(tcfg).to(DEV)
NKV, HD, NH = tcfg.num_key_value_heads, tcfg.head_dim, tcfg.num_attention_heads; REP = NH // NKV
def rot(K, p):     # K (h, n, d) float, p (3, n)
    cos, sin = rope(torch.zeros(1, K.shape[1], 1, device=DEV, dtype=torch.float32), p.to(DEV).view(3, 1, -1))
    return apply_rotary_pos_emb(K[None].float(), K[None].float(), cos, sin)[1][0]
vids = sorted(os.path.basename(f)[:-3] for f in glob.glob(f'{args.dir}/*.pt') if not f.endswith('_cov.pt'))
assert len(vids) >= 2, vids
print('videos', vids, flush=True)
SN = [int(s) for s in args.snaps.split(',')]

def combine(a, b):
    """Chan's parallel formula on (n, mean, M2) float64."""
    if a is None: return b
    n = a[0] + b[0]; dl = b[1] - a[1]
    return (n, a[1] + dl * (b[0] / n), a[2] + b[2] + (dl[..., :, None] * dl[..., None, :]) * (a[0] * b[0] / n))
def cumcov(v):
    """cumulative (chunks -> (n, mean, M2)) on DEV, prefix increment (chunks = 0) excluded."""
    cv = torch.load(f'{args.dir}/{v}_cov.pt', weights_only=False)['cov']; out = {}; acc = None
    assert cv[0]['chunks'] == 0
    for inc in cv[1:]:
        acc = combine(acc, (float(inc['n']), inc['mean'].double().to(DEV), inc['m2'].double().to(DEV))); out[inc['chunks']] = acc
    return out
def basis(st, r):
    n, mu, M2 = st; C = M2 / n
    w, U = torch.linalg.eigh(C)                       # ascending
    return mu.float(), U[..., -r:].flip(-1).float(), w.flip(-1)
FINAL = {}
for v in vids:
    cc = cumcov(v); FINAL[v] = tuple(t.cpu() if torch.is_tensor(t) else t for t in cc[max(cc)]); del cc
torch.cuda.empty_cache()

def enc_dec(X, mu, U, quant=True):
    """X (m, d) float, mu (d,), U (d, r) -> reconstruction (m, d)"""
    c = (X - mu) @ U
    if quant:
        s = (c.abs().amax(-1, keepdim=True) / 127.0).half().float().clamp_min(6e-8)
        c = (c / s).round().clamp(-127, 127) * s
    return mu + c @ U.T
def q4g(X, g=64):
    Xg = X.view(X.shape[0], -1, g); s = (Xg.abs().amax(-1, keepdim=True) / 7.0).half().float().clamp_min(6e-8)
    return ((Xg / s).round().clamp(-7, 7) * s).view_as(X)
def q8(X):
    s = (X.abs().amax(-1, keepdim=True) / 127.0).half().float().clamp_min(6e-8)
    return (X / s).round().clamp(-127, 127) * s

def att_stats(Q, K, V, K2, V2, keep2=None, Ks=None, Vs=None):
    """Q (16, nq, d); K/V (4, n, d) reference cache; K2/V2 candidate cache (or keep2 mask for 'drop'); optional Ks/Vs (4, nq, d) =
    the queries' own keys (query i sees own keys 0..i, never compressed). Returns per-query rel (nq,) and kl (nq,) or None."""
    nq = Q.shape[1]; num = torch.zeros(nq, device=DEV); den = torch.zeros(nq, device=DEV); kl = torch.zeros(nq, device=DEV)
    cm = None if Ks is None else torch.triu(torch.ones(nq, nq, dtype=torch.bool, device=DEV), 1)   # True = masked (future)
    for g in range(NKV):
        q = Q[g * REP:(g + 1) * REP]                     # heads mapped to kv head g (repeat_interleave order)
        def logits(Kc):
            l = q @ Kc.T / math.sqrt(HD)
            if Ks is not None: l = torch.cat([l, (q @ Ks[g].T / math.sqrt(HD)).masked_fill(cm, float('-inf'))], -1)
            return l
        Vx = (lambda Vc: Vc if Ks is None else torch.cat([Vc, Vs[g]], 0))
        lp1 = torch.log_softmax(logits(K[g]), -1); o1 = lp1.exp() @ Vx(V[g])
        if keep2 is not None:
            l2 = q @ K[g].T / math.sqrt(HD); l2 = l2.masked_fill(~keep2[None, None, :], float('-inf'))
            if Ks is not None: l2 = torch.cat([l2, (q @ Ks[g].T / math.sqrt(HD)).masked_fill(cm, float('-inf'))], -1)
            o2 = torch.softmax(l2, -1) @ Vx(V[g])
        else:
            lp2 = torch.log_softmax(logits(K2[g]), -1); o2 = lp2.exp() @ Vx(V2[g])
            kl += (lp1.exp() * (lp1 - lp2)).nan_to_num(0.0).sum(-1).mean(0)
        num += ((o2 - o1) ** 2).sum((0, 2)); den += (o1 ** 2).sum((0, 2))
    return num.sqrt() / den.sqrt(), (None if keep2 is not None else kl / NKV)

CONDS = ['identity', 'global_loo', 'online4', 'online_all', 'self_full', 'store_fit', 'global_loo_f', 'online4_f', 'int8_full', 'int4_full', 'drop']
if args.conds: CONDS = [c_ for c_ in CONDS if c_ in args.conds.split(',')]; assert CONDS
rows = []; meta = {}
for v in vids:
    d = torch.load(f'{args.dir}/{v}.pt', weights_only=False)
    kind = d['kind']; n = len(kind); score = d['score']; evk = d['evk']; pos = d['pos']; L8 = d['layers']
    store = (kind == 1) | (kind == 4); ist = store.nonzero().squeeze(1)
    nfull_store = args.full_budget - int((kind == 0).sum()) - int((kind == 2).sum())
    top = ist[score[ist].argsort(descending=True)[:max(0, nfull_store)]]
    card3 = store.clone(); card3[top] = False
    settings = {'all_store': store, 'card3': card3}
    others = [u for u in vids if u != v]; G = None
    for u in others: G = combine(G, tuple(t.to(DEV) if torch.is_tensor(t) else t for t in FINAL[u]))
    B_glob = basis(G, args.r); B_self = basis(tuple(t.to(DEV) if torch.is_tensor(t) else t for t in FINAL[v]), args.r); del G
    cks = cumcov(v); B_snap = {c: basis(cks[c], args.r)[:2] for c in cks}; del cks; torch.cuda.empty_cache()
    sn4 = [s for s in SN if s in B_snap]; assert sn4 and sn4[0] == SN[0], (sn4, sorted(B_snap)[:5])
    # rope check: rotating the dumped pre-RoPE K with this rope module reproduces the cached K
    ropechk = max(float((rot(d['Kpre'][j].float().to(DEV), pos) - d['K'][j].float().to(DEV)).abs().max()) for j in range(len(L8)))
    assert ropechk < max(0.1, 1.5 * d['rerot_maxabs']), ('rope module mismatch', ropechk, d['rerot_maxabs'])
    meta[v] = dict(n=n, nchunks=d['nchunks'], kinds={int(t): int((kind == t).sum()) for t in (0, 1, 2, 4)}, snaps4=sn4, n_ckpt=len(B_snap),
                   n_full_store_card3=int(len(top)), card3_full_kinds={int(t): int((kind[top] == t).sum()) for t in (1, 4)},
                   n_compressed={s: int(m.sum()) for s, m in settings.items()}, evk_min=int(evk[store].min()), rope_check_maxabs=ropechk,
                   dump_rerot_maxabs=d['rerot_maxabs'], acc=float(np.mean([q['pred'] == q['gt'] for q in d['questions']])), nq=len(d['questions']))
    QS = {'q_all': [], 'q_last': [], 'chunk': []}
    for j, li in enumerate(L8):
        QS['q_all'].append(torch.cat([q['q'][li] for q in d['questions']], 1).float())
        QS['q_last'].append(torch.cat([q['q'][li][:, -1:] for q in d['questions']], 1).float())
        QS['chunk'].append(torch.cat([d['qchunk'][k]['q'][li] for k in sorted(d['qchunk'])], 1).float())
    share = []
    for sname, cm in settings.items():
        ci = cm.nonzero().squeeze(1); ciD = ci.to(DEV); e_ = evk[ci] + 1     # chunks seen when the token left the window
        if len(ci) == 0: continue
        def pick(snaps):
            ss = torch.tensor(sorted(snaps)); idx = torch.searchsorted(ss, e_, right=True) - 1
            assert int(idx.min()) >= 0, 'token evicted before the first snapshot'
            return ss[idx].to(DEV)
        a4 = pick(sn4); aall = pick(list(B_snap))
        meta[v][f'{sname}_snap_use4'] = {int(s): int((a4 == s).sum()) for s in sn4}
        for j, li in enumerate(L8):
            Kref = d['K'][j].float().to(DEV); Vref = d['V'][j].float().to(DEV); Kp = d['Kpre'][j].float().to(DEV)
            Xk = Kp[:, ciD]; Xv = Vref[:, ciD]; pc = pos[:, ci]
            sx = torch.stack([Xk.double().mean(1), Xv.double().mean(1)])
            Ct = torch.stack([(Xk.double() - sx[0][:, None]).transpose(1, 2) @ (Xk.double() - sx[0][:, None]),
                              (Xv.double() - sx[1][:, None]).transpose(1, 2) @ (Xv.double() - sx[1][:, None])])
            Bst = basis((float(len(ci)), sx, Ct), args.r)
            if sname == 'all_store':
                w = B_self[2][j]; share.append(float((w[:, :, :args.r].sum(-1) / w.sum(-1)).mean()))
            def recon(cond):
                if cond == 'identity': return Xk.clone(), Xv.clone()
                Rk = torch.empty_like(Xk); Rv = torch.empty_like(Xv)
                for h in range(NKV):
                    for t, X, R in ((0, Xk, Rk), (1, Xv, Rv)):
                        if cond == 'int8_full': R[h] = q8(X[h]); continue
                        if cond == 'int4_full': R[h] = q4g(X[h]); continue
                        quant = not cond.endswith('_f'); base = cond[:-2] if cond.endswith('_f') else cond
                        if base == 'global_loo': R[h] = enc_dec(X[h], B_glob[0][j, t, h], B_glob[1][j, t, h], quant)
                        elif base == 'self_full': R[h] = enc_dec(X[h], B_self[0][j, t, h], B_self[1][j, t, h], quant)
                        elif base == 'store_fit': R[h] = enc_dec(X[h], Bst[0][t, h], Bst[1][t, h], quant)
                        elif base in ('online4', 'online_all'):
                            asg = a4 if base == 'online4' else aall
                            for s in torch.unique(asg).tolist():
                                m = asg == s; R[h][m] = enc_dec(X[h][m], B_snap[s][0][j, t, h], B_snap[s][1][j, t, h], quant)
                        else: raise ValueError(cond)
                return Rk, Rv
            for cond in CONDS:
                if cond == 'drop':
                    keep2 = torch.ones(n, dtype=torch.bool, device=DEV); keep2[ciD] = False; K2 = V2 = None; rk = rv = 1.0
                else:
                    Rk, Rv = recon(cond)
                    rk = float((Rk - Xk).norm() / Xk.norm()); rv = float((Rv - Xv).norm() / Xv.norm())
                    K2 = Kref.clone(); V2 = Vref.clone(); keep2 = None
                    K2[:, ciD] = (Kref[:, ciD] + rot(Rk - Xk, pc)).bfloat16().float(); V2[:, ciD] = (Vref[:, ciD] + (Rv - Xv)).bfloat16().float()
                for qn in ['q_all', 'q_last', 'chunk', 'q_self']:
                    if qn == 'q_self':
                        rl, kls = [], []
                        for q in d['questions']:
                            Qq = q['q'][li].float().to(DEV)          # own keys below are as cached by the model (already rotated)
                            Ks = q['qkv'][li][0].float().to(DEV); Vs = q['qkv'][li][1].float().to(DEV)
                            r_, k_ = att_stats(Qq, Kref, Vref, K2, V2, keep2, Ks, Vs); rl.append(r_); kls.append(k_)
                        rel = torch.cat(rl); kl = None if kls[0] is None else torch.cat(kls); nq = len(rel)
                    else:
                        Qj = QS[qn][j].to(DEV); rel, kl = att_stats(Qj, Kref, Vref, K2, V2, keep2); nq = int(Qj.shape[1])
                    rows.append(dict(video=v, setting=sname, cond=cond, layer=li, qset=qn, nq=nq, rel=float(rel.mean()), kl=None if kl is None else float(kl.mean()),
                                     rel_med=float(rel.median()), recK=rk, recV=rv))
            for qn in ['q_all', 'q_last', 'chunk']:           # attention mass on the compressed tokens (reference cache, cache-only keys)
                Qj = QS[qn][j].to(DEV); mass = 0.0
                for g in range(NKV):
                    p = torch.softmax(Qj[g * REP:(g + 1) * REP] @ Kref[g].T / math.sqrt(HD), -1); mass += float(p[..., ciD].sum(-1).mean()) / NKV
                rows.append(dict(video=v, setting=sname, cond='_mass', layer=li, qset=qn, nq=int(Qj.shape[1]), rel=mass, kl=None, rel_med=None, recK=None, recV=None))
    meta[v]['eig_share64_self_mean'] = float(np.mean(share))
    print(v, json.dumps(meta[v]), flush=True)
    del d, QS, B_snap; torch.cuda.empty_cache()
json.dump(dict(args=vars(args), meta=meta, rows=rows), open(args.out, 'w'), allow_nan=False)
agg = collections.defaultdict(list)
for r in rows: agg[(r['setting'], r['qset'], r['cond'], r['video'])].append(r['rel'])
for st in ['all_store', 'card3']:
    for qn in ['q_all', 'q_self', 'q_last', 'chunk']:
        print(f'== {st} {qn}  rel err (mean of 8 layers, then mean of {len(vids)} videos) | per video')
        for cond in ['_mass'] + CONDS:
            per = [float(np.mean(agg[(st, qn, cond, v)])) if agg[(st, qn, cond, v)] else float('nan') for v in vids]
            print('%-13s %.4f |' % (cond, np.mean(per)), ' '.join('%.4f' % p for p in per))
print('DONE', flush=True)
