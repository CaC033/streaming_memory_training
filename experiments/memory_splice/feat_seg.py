"""Per-chunk features for an offline search of online semantic merge rules (interrupted splices; base-model stream, 16 s chunks).
Saved per stream: chunk token counts; chunk -> segment (video id, role, visit index); mean visual hidden state of each chunk at the 8 full-attention
layer inputs (fp16); the semantic-routing writer's key (c6_sem) and the QA-only writer's compressed tokens averaged (c6_time); question features
(question encoded alone; mean over tokens at the same layers, stem only and with options); ask chunks for 120/240/480 s after evidence."""
import os, sys, json, math, random, argparse, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--split'); ap.add_argument('--part', type=int); ap.add_argument('--nparts', type=int); ap.add_argument('--n', type=int, default=300)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc4 import *
CH = 16; DISTS = [120, 240, 480]
WS = {}
for nm, ck, route in [('sem', 'runs/c6_sem/ckpt.pt', 'cosine'), ('time', 'runs/c6_time/ckpt.pt', 'time')]:
    st = torch.load(ck, map_location='cpu', weights_only=False); w = Writer4(m=16, K=4, route=route, merge='exact', span=2).to(DEV); print(nm, w.load_state_dict(st['writer'], strict=False), flush=True); w.eval(); WS[nm] = w
if args.split == 'test': SS = json.load(open('data/interrupt_test.json'))[:args.n]
else:
    SS = [s for s in json.load(open('data/interrupt_train.json')) if s.get('post', 0) >= 120]; random.Random(5).shuffle(SS); SS = SS[:args.n]
SS = [s for i, s in enumerate(SS) if i % args.nparts == args.part]
def chunk_segments(s, nch):
    T0, iv, vis = 0, [], {}
    for j, seg in enumerate(s['segments']):
        n = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n == 0: continue
        v = None
        if seg['role'] == 'evidence': vis[seg['video']] = vis.get(seg['video'], 0) + 1; v = vis[seg['video']]
        iv.append((T0, T0 + n, j, seg['video'], seg['role'], v)); T0 += n
    out = []
    for k in range(nch):
        a, b = k * CH, min(T0, k * CH + CH); best = max(iv, key=lambda x: max(0, min(b, x[1]) - max(a, x[0])))
        ov = {x[2]: max(0, min(b, x[1]) - max(a, x[0])) for x in iv if min(b, x[1]) > max(a, x[0])}
        out.append(dict(seg=best[2], video=best[3], role=best[4], visit=best[5], overlap=ov))
    return out
def qfeat(text):
    ids = torch.tensor(proc.tokenizer.encode('\n' + text, add_special_tokens=False), device=DEV)[None]
    CAP['on'] = True; CAP['H'] = {}
    with torch.no_grad(): lm(input_ids=ids, use_cache=False)
    CAP['on'] = False; return torch.stack([CAP['H'][li].float().mean(0) for li in FULL]).half().cpu()
REC = []
for s in SS:
    S = build_gpu(build_cpu(s)); nC = len(S['spans']); P = S['P']; feats, keys, tmean, ntok = [], [], [], []
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']
            feats.append(torch.stack([H[li].float().mean(0) for li in FULL]).half().cpu()); ntok.append(b_ - a_)
            p, z = WS['sem'].compress_acc(H); keys.append(WS['sem'].key(WS['sem'].adapt(p)).float().cpu())
            p, z = WS['time'].compress_acc(H); tmean.append(WS['time'].adapt(p).float().mean(1).half().cpu())       # (8 layers, 4096)
            del H
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks[d] = k
    stem = s['question'].split('\n')[0]
    REC.append(dict(qid=s['qid'], ntok=ntok, chunks=chunk_segments(s, nC), ev_chunks=all_ev_chunks(s), asks=asks, feat=torch.stack(feats), key=torch.stack(keys), tok=torch.stack(tmean),
                    q_stem=qfeat(stem), q_full=qfeat(s['question'])))
    print(s['qid'], nC, flush=True); del S, cache; torch.cuda.empty_cache()
os.makedirs('results/segfeat', exist_ok=True); torch.save(REC, f'results/segfeat/{args.split}_p{args.part}.pt'); print('ALL_DONE', flush=True)
