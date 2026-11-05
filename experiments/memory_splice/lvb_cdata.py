"""Stage 5 data. Stream an LVBench video (4K window, native state). Keep all evicted student KV (8 full-attention layers) on CPU.
At the end build, per layer: a query set (sampled chunk queries + all tokens of the video's questions, post-RoPE) and the target = attention of
those queries over ALL evicted tokens: output o_t and log-mass L_t per query head. Save a 10% member subsample (keys, values) with chunk ids,
grouping ids (fixed 8-chunk groups; untrained layer-8 index segments at 0.7) and full member counts per group."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out_dir'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--member_frac', type=float, default=0.1); ap.add_argument('--chunk_q', type=int, default=8); ap.add_argument('--max_q', type=int, default=2500)
args = ap.parse_args(); os.makedirs(args.out_dir, exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = args.window; CH = 16; GRP = 8; TAU = 0.7
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
HK = {'on': False, 'h': None}
def _post7(mod, a, kw, out):
    if HK['on']: HK['h'] = lm.layers[8].input_layernorm((out[0] if isinstance(out, (tuple, list)) else out)[0]).detach()
lm.layers[7].register_forward_hook(_post7, with_kwargs=True)
TR = torch.load('results/lab/splice_train_p0.pt', weights_only=False); mu8 = torch.stack([x.float().mean(0) for r in TR for x in r['F8']]).mean(0).to(DEV); del TR
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
for v in args.videos.split(':'):
    out = f'{args.out_dir}/{v}.pt'
    if os.path.exists(out): continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; g = torch.Generator(device=DEV).manual_seed(0)
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; cpu_kv = {}; qbank = {li: [] for li in FULL}; segs = []; seg_of = {}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; HK['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            m = S['ids'][a:b] == VTOK; lab = F.normalize(HK['h'][m].float().mean(0) - mu8, dim=0)
            if segs:
                sims = torch.stack([F.normalize(s_, dim=0) @ lab for s_ in segs]); j = int(sims.argmax())
                if float(sims[j]) >= TAU: segs[j] += lab; seg_of[k] = j
                else: segs.append(lab.clone()); seg_of[k] = len(segs) - 1
            else: segs.append(lab.clone()); seg_of[k] = 0
            for li in FULL: qbank[li].append(queries(H, li, S['pos'][:, :, a:b], n=args.chunk_q).cpu())
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk in {x for x, _ in keep}: continue
                    o0, o1 = pos_in[kk]; cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); qq = {li: [] for li in FULL}
        for x in byv[v]:     # question queries (all question tokens)
            st = snapshot(cache); CAP['on'] = True; CAP['H'] = {}; answer(S, cache, mp, x['question']); CAP['on'] = False; HQ = CAP['H']; restore(cache, st)
            for li in FULL:
                nq = HQ[li].shape[0]; qq[li].append(queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=nq).cpu())
        ks = sorted(cpu_kv); rec = dict(video=v, chunks=ks, n_chunks=nC, layers={})
        nper = [cpu_kv[kk][0][0].shape[2] for kk in ks]; chunk_id = torch.cat([torch.full((n,), kk) for kk, n in zip(ks, nper)])
        grp_fixed = chunk_id // GRP; grp_sem = torch.tensor([seg_of[int(c)] for c in chunk_id])
        nm = len(chunk_id); sel = torch.randperm(nm, generator=torch.Generator().manual_seed(0))[:max(1, int(args.member_frac * nm))].sort().values
        rec.update(chunk_id=chunk_id[sel], grp_fixed=grp_fixed[sel], grp_sem=grp_sem[sel],
                   count_fixed=torch.bincount(grp_fixed), count_sem=torch.bincount(grp_sem), n_members=nm)
        for i, li in enumerate(FULL):
            Kall = torch.cat([cpu_kv[kk][i][0] for kk in ks], 2).to(DEV); Vall = torch.cat([cpu_kv[kk][i][1] for kk in ks], 2).to(DEV)   # (1, 4, n, 256)
            cq = torch.cat(qbank[li], 2); qn = torch.cat(qq[li], 2) if qq[li] else cq[:, :, :0]
            nc = max(0, args.max_q - qn.shape[2]); cq = cq[:, :, torch.randperm(cq.shape[2], generator=torch.Generator().manual_seed(1))[:nc]]
            Qa = torch.cat([cq, qn], 2).to(DEV)                                                                     # (1, 16, nq, 256)
            rep = Qa.shape[1] // Kall.shape[1]; O = torch.zeros(Qa.shape[1], Qa.shape[2], 256, device=DEV); Lm = torch.zeros(Qa.shape[1], Qa.shape[2], device=DEV)
            for h in range(Qa.shape[1]):
                lg = (Qa[0, h].float() @ Kall[0, h // rep].float().T) / 16.0; Lm[h] = torch.logsumexp(lg, -1); O[h] = torch.softmax(lg, -1) @ Vall[0, h // rep].float(); del lg
            rec['layers'][li] = dict(K=Kall[0][:, sel].cpu(), V=Vall[0][:, sel].cpu(), Q=Qa[0].cpu(), O=O.to(torch.bfloat16).cpu(), L=Lm.cpu(), n_question_q=int(qn.shape[2]))
            del Kall, Vall, Qa
    torch.save(rec, out); print(v, 'chunks', nC, 'members', nm, 'segments', len(segs), 'sec', round(time.time() - t0, 1), flush=True)
    del cache, cpu_kv, S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
