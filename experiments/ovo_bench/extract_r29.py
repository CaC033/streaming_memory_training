
"""ovo-29/30/32 shared extraction (CPU, zero GPU). For each of the 5 store-A KV dumps (results/lvb_kvcodec/<v>.pt, kvcodec/dump_kv.py)
and each question: exact answer-time attention of the question prompt tokens over the final cache, per full-attention layer and query head.
softmax(q k^T / sqrt(256)) over [all cache entries (sink, store, recent; no mask) + the question's own keys (causal)], as in HF eager
attention of Qwen3.5 (scaling head_dim**-0.5; GQA: query head h reads KV head h // 4, = repeat_interleave). q = dumped queries (after q_norm
+ RoPE) of the answering pass; K = cached keys (after k_norm + RoPE, bf16).
Output results/r29/att/<v>.npz:
  A     (nq, 8, 16, N) float32: attention on each cache entry, mean over the prompt tokens
  Alast (nq, 8, 16, N) float32: same, last prompt token only (the token that produces the answer letter)
  own, ownlast (nq, 8, 16): attention mass on the question's own tokens
  kind, chk, score, cnt (N); knorm (8, 4, N) pre-RoPE key norm per KV head; qid, gt, pred, nt (nq)
Usage: python extract_r29.py [video ...]   (default: all 5)"""
import torch, numpy as np, sys, os, time
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS = sys.argv[1:] or ['f8DKD78BrQA', 'oZEVgDXJwCc', 'S8vPx-u9p_A', 'ihfjEFGdZdc', 'k2FIFQIYBvA']
OD = f'{B}/results/r29/att'; os.makedirs(OD, exist_ok=True)
for v in VIDS:
    t0 = time.time()
    d = torch.load(f'{B}/results/lvb_kvcodec/{v}.pt', map_location='cpu', weights_only=False)
    LAY = d['layers']; N = len(d['kind']); Q = d['questions']; nq = len(Q)
    A = np.zeros((nq, 8, 16, N), np.float32); AL = np.zeros_like(A); own = np.zeros((nq, 8, 16), np.float32); ownl = np.zeros_like(own)
    maxerr = 0.0
    for j, li in enumerate(LAY):
        K = d['K'][j].float()                                   # (4, N, 256)
        for i, x in enumerate(Q):
            q = x['q'][li].float(); nt = q.shape[1]              # (16, nt, 256)
            Kq = x['qkv'][li][0].float()                         # (4, nt, 256) question's own keys
            qg = q.view(4, 4, nt, 256)                           # head h = g*4 + r reads KV head g
            sc = torch.einsum('grtd,gnd->grtn', qg, K) / 16.0
            so = torch.einsum('grtd,gmd->grtm', qg, Kq) / 16.0
            so = so.masked_fill(torch.ones(nt, nt, dtype=torch.bool).triu(1), float('-inf'))
            m = torch.maximum(sc.amax(-1), so.amax(-1))[..., None]
            ec = torch.exp(sc - m); eo = torch.exp(so - m); Z = ec.sum(-1, keepdim=True) + eo.sum(-1, keepdim=True)
            pc = ec / Z; po = eo / Z
            maxerr = max(maxerr, float((pc.sum(-1) + po.sum(-1) - 1).abs().max()))
            A[i, j] = pc.mean(2).reshape(16, N).numpy(); AL[i, j] = pc[:, :, -1].reshape(16, N).numpy()
            own[i, j] = po.sum(-1).mean(-1).reshape(16).numpy(); ownl[i, j] = po[:, :, -1].sum(-1).reshape(16).numpy()
    knorm = np.stack([d['Kpre'][j].float().norm(dim=-1).numpy() for j in range(8)])     # (8, 4, N)
    # check: cached K re-derived from Kpre has the same norm (RoPE is a rotation)
    kn2 = np.stack([d['K'][j].float().norm(dim=-1).numpy() for j in range(8)]); nerr = float(np.abs(kn2 - knorm).max() / knorm.max())
    np.savez(f'{OD}/{v}.npz.tmp.npz', A=A, Alast=AL, own=own, ownlast=ownl, kind=d['kind'].numpy(), chk=d['chk'].numpy(), score=d['score'].numpy(),
             cnt=d['cnt'].numpy(), knorm=knorm, qid=np.array([x['id'] for x in Q]), gt=np.array([x['gt'] for x in Q]), pred=np.array([x['pred'] for x in Q]),
             nt=np.array([x['q'][LAY[0]].shape[1] for x in Q]), layers=np.array(LAY))
    os.replace(f'{OD}/{v}.npz.tmp.npz', f'{OD}/{v}.npz')
    k = d['kind'].numpy(); st = k == 1
    print(v, 'N', N, 'nq', nq, 'store', int(st.sum()), 'softmax sum err %.1e' % maxerr, 'norm rel err %.1e' % nerr,
          'mass sink/store/recent/own (layer-head mean) %.3f %.3f %.3f %.3f' % (A[:, :, :, k == 0].sum(-1).mean(), A[:, :, :, st].sum(-1).mean(), A[:, :, :, k == 2].sum(-1).mean(), own.mean()),
          'sec %.0f' % (time.time() - t0), flush=True)
    del d, A, AL
print('EXTRACT_DONE', flush=True)

