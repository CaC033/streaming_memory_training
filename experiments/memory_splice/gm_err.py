"""Interpreter-2-b step 1 (no training, no QA): how well does a merged-key representative reproduce its members' total attention mass for real LVBench question queries?
Stream as lvb_store (1 fps, 16 s chunks, 4K window). Every 6th chunk, when it is evicted, keep the post-RoPE keys (8 full-attention layers) of its visual tokens
and group them greedily (cosine > 0.7 of normalised layer-23-input hidden states, within the chunk, as in ev_rep). At video end, question queries (16 question tokens,
answer pass on the window) are compared per (layer, query head, group with n>=2): exact = logsumexp_i q.k_i/sqrt(d) vs
 A1 post-rotation mean + log n; A2 de-rotated mean re-rotated at the median member position + log n; A3 = A2 with log(n*coherence), coherence = |mean|/mean|k|;
 A4 = A2 with the mean rescaled to the mean member norm; A5 = A2 + (q.u)^2/(2d), u = sqrt(top eigenvalue) * top eigenvector of the de-rotated member covariance.
Kill (pre-registered): A5 median |error| not >= 30% below A3."""
import os, json, time, copy, argparse, numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--every', type=int, default=6)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = args.window; CH = 16; HD = 256; RD = 64
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T))
def rot(x, pos, inv=False):   # x [1, H, n, 256] float; pos [3, 1, n]
    cos, sin = lm.rotary_emb(torch.zeros(1, x.shape[2], 1, device=DEV), pos)
    y, _ = _rope(x, x, cos.float(), (-sin if inv else sin).float()); return y
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return [g for g in out if len(g) >= 2]
vids = args.videos.split(':') if args.videos else sorted(byv)
fo = open(args.out, 'a')
for v in vids:
    t0 = time.time(); S = build_video(v); nC = len(S['spans']); P = S['P']; c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; Hc = {}; saved = []
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False
            m = S['ids'][a:b] == VTOK
            if k % args.every == 0: Hc[k] = (CAP['H'][23][m].clone(), m.nonzero().squeeze(1) + a)
            S['VC'].pop(k, None); win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep} and kk in Hc:
                        h23, gidx = Hc.pop(kk); o0 = pos_in[kk][0]; loc = gidx - S['spans'][kk][0] + o0
                        Ks = [cache.layers[li].keys[:, :, loc].float().clone() for li in FULL]; pos = S['pos'][:, :, gidx]
                        saved.append(dict(K=Ks, pos=pos, groups=group(h23)))
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); errs = {f'A{i}': [] for i in range(1, 6)}; shr = []
        for x in byv[v]:
            CAP['on'] = True; CAP['H'] = {}; st = {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
            answer(S, cache, mp, x['question']); CAP['on'] = False; HQ = CAP['H']
            for i, L in enumerate(cache.layers):
                if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
                else: L.recurrent_states, L.conv_states = st[i]
            for j, li in enumerate(FULL):
                nq = HQ[li].shape[0]; qv = queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=min(16, nq)).float()[0]   # [16 heads, nq, 256]
                for sv in saved[::2]:
                    K = sv['K'][j][0]; Ku = rot(sv['K'][j], sv['pos'], inv=True)[0]          # [4, n, 256]
                    for g in sv['groups'][:8]:
                        n = len(g); kk = K[:, g]; ku = Ku[:, g]; mu = ku.mean(1, keepdim=True); gm = int(g[n // 2]); pm = sv['pos'][:, :, gm:gm + 1]
                        mr = rot(mu[None], pm)[0]; nrm = ku.norm(dim=-1).mean(1, keepdim=True); coh = (mu.norm(dim=-1) / nrm).clamp(min=1e-6)
                        C = torch.einsum('hni,hnj->hij', ku - mu, ku - mu) / n; ev, evec = torch.linalg.eigh(C); u = (ev[:, -1:].clamp(min=0).sqrt() * evec[:, :, -1])[:, None]
                        ur = rot(u[None], pm)[0]; ms = rot((mu * nrm[..., None] / mu.norm(dim=-1, keepdim=True))[None], pm)[0]
                        rep = qv.shape[0] // K.shape[0]; R_ = lambda t: t.repeat_interleave(rep, 0)
                        ex = torch.logsumexp(torch.einsum('hqd,hnd->hqn', qv, R_(kk)) / 16, -1); ln = np.log(n)
                        dot = lambda t: torch.einsum('hqd,hd->hq', qv, R_(t))
                        a1 = dot(kk.mean(1)) / 16 + ln; a2 = dot(mr[:, 0]) / 16 + ln; a3 = a2 + torch.log(R_(coh[:, 0]))[:, None]
                        a4 = dot(ms[:, 0]) / 16 + ln; a5 = a2 + dot(ur[:, 0]) ** 2 / (2 * HD)
                        for nm, a in zip(['A1', 'A2', 'A3', 'A4', 'A5'], [a1, a2, a3, a4, a5]): errs[nm].append((a - ex).abs().mean().item())
                        if j == 0:
                            var_rot = (ku - mu)[..., :RD].pow(2).sum(-1).mean().item(); var_all = (ku - mu).pow(2).sum(-1).mean().item(); shr.append(var_rot / max(var_all, 1e-9))
        rec = dict(video=v, n_saved=len(saved), n_groups=sum(len(s['groups']) for s in saved), median_abs_err={k: float(np.median(e)) for k, e in errs.items()},
                   mean_abs_err={k: float(np.mean(e)) for k, e in errs.items()}, n_err=len(errs['A1']), rotary_share_of_member_variance=float(np.mean(shr)) if shr else None)
        fo.write(json.dumps(rec) + '\n'); fo.flush(); print(v, rec['median_abs_err'], round(time.time() - t0), 's', flush=True)
    del cache, S, saved; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
