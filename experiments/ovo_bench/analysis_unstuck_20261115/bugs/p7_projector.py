
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, math, glob, os
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results'; torch.set_num_threads(4)
class Proj100(nn.Module):
    def __init__(s, scale, m=8, din=2048, hid=2048, dout=2048):
        super().__init__(); s.m = m; s.dout = dout; s.ln = nn.LayerNorm(din, elementwise_affine=False); s.l1 = nn.Linear(din, hid); s.l2 = nn.Linear(hid, m * dout); s.gain = nn.Parameter(torch.ones(dout)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, s.m, s.dout); return h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain
ck = torch.load(f'{R}/r104/warm/final.pt', map_location='cpu', weights_only=False); sc = float(ck.pop('VIS_RMS')); P = Proj100(sc); print('load_state_dict:', P.load_state_dict({k: v.float() for k, v in ck.items()}, strict=True)); P.eval()
g = P.gain.detach(); print('VIS_RMS (target scale)', round(sc, 5), '| gain: mean %.4f min %.4f max %.4f rms %.4f' % (g.mean(), g.min(), g.max(), g.pow(2).mean().sqrt()))
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; W = torch.from_numpy(np.concatenate([np.load(f'{R}/r101/r83v/v/{v}.npz')['tile'].astype(np.float32) for v in VALL])); vid = np.concatenate([[i] * len(np.load(f'{R}/r101/r83v/v/{v}.npz')['tile']) for i, v in enumerate(VALL)])
print('LVBench segments', tuple(W.shape), '| WeMM vector norm mean %.3f | mean pairwise cos of WeMM vectors (random pairs) %.3f' % (W.norm(dim=-1).mean(), float(Fn.cosine_similarity(W[torch.randperm(len(W))], W, dim=-1).mean())))
with torch.no_grad(): A = P(W); P.train(); torch.manual_seed(0); Ad = P(W); P.eval()
print('soft tokens', tuple(A.shape), '| RMS per token: mean %.5f min %.5f max %.5f (target %.5f)' % (A.pow(2).mean(-1).sqrt().mean(), A.pow(2).mean(-1).sqrt().min(), A.pow(2).mean(-1).sqrt().max(), sc))
mu = A.mean(0, keepdim=True); print('shared-direction share (energy of the mean token / mean energy), per slot:', (mu.pow(2).sum(-1) / A.pow(2).sum(-1).mean(0)).squeeze(0).numpy().round(3).tolist(), '| mean over slots %.3f' % float((mu.pow(2).sum(-1) / A.pow(2).sum(-1).mean(0)).mean()))
perm = torch.randperm(len(W), generator=torch.Generator().manual_seed(1)); same = torch.from_numpy(vid)[perm] == torch.from_numpy(vid)
cs = Fn.cosine_similarity(A[perm], A, dim=-1); print('cos between soft tokens of two random segments (same slot): different videos %.3f | same video %.3f' % (float(cs[~same].mean()), float(cs[same].mean())))
Ac = A - mu; csc = Fn.cosine_similarity(Ac[perm], Ac, dim=-1); print('  after removing the shared mean: different videos %.3f | same video %.3f' % (float(csc[~same].mean()), float(csc[same].mean())))
sl = Fn.cosine_similarity(A[:, :, None], A[:, None], dim=-1).mean(0); print('cos between the 8 slots of the same segment (off-diagonal mean %.3f, min %.3f, max %.3f)' % (float(sl[~torch.eye(8, dtype=torch.bool)].mean()), float(sl[~torch.eye(8, dtype=torch.bool)].min()), float(sl[~torch.eye(8, dtype=torch.bool)].max())))
slc = Fn.cosine_similarity(Ac[:, :, None], Ac[:, None], dim=-1).mean(0); print('  same, after removing each slot mean: off-diagonal mean %.3f' % float(slc[~torch.eye(8, dtype=torch.bool)].mean()))
X = Ac.reshape(len(W), -1); s = torch.linalg.svdvals(X[:1500]); pr = float(s.pow(2).sum() ** 2 / s.pow(4).sum()); print('participation ratio of the centred soft-token matrix (first 1500 segments, 16384 dims): %.1f | WeMM inputs: %.1f' % (pr, float((lambda t: t.pow(2).sum() ** 2 / t.pow(4).sum())(torch.linalg.svdvals((W - W.mean(0))[:1500])))))
print('dropout left on at evaluation would change soft tokens by (relative L2): %.3f' % float((Ad - A).norm() / A.norm()))
# marker-token embeddings vs soft tokens
try:
    from safetensors import safe_open
    f = safe_open('/data/gpfs/projects/punim2888/models/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors', 'pt'); nm = [k for k in f.keys() if 'embed_tokens' in k]; print('embedding tensor', nm)
    tkj = json.load(open('/data/gpfs/projects/punim2888/models/Qwen3.5-2B/tokenizer.json')); ids = {a['content']: a['id'] for a in tkj['added_tokens'] if a['content'] in ('<|vision_start|>', '<|vision_end|>', '<|video_pad|>', '<|im_start|>')}
    sl_ = f.get_slice(nm[0]); rms = lambda t: float(t.float().pow(2).mean().sqrt())
    print('embedding RMS:', {k: round(rms(sl_[i:i + 1]), 5) for k, i in ids.items()}, '| 2000 ordinary tokens (ids 1000-3000): %.5f' % rms(sl_[1000:3000]), '| soft tokens %.5f' % float(A.pow(2).mean().sqrt()))
except Exception as e: print('embedding check not run:', type(e).__name__, e)
# rotary: frequency pairs scrambled by a position offset
inv = 1.0 / (1e7 ** (np.arange(32) / 32)); 
for d in (10, 100, 732, 1464, 50000): print(f'rotary: offset {d}: pairs with phase > pi/2: {int((inv * d > math.pi / 2).sum())} of 32 (= {2 * int((inv * d > math.pi / 2).sum())} of 256 key dims per head)')
