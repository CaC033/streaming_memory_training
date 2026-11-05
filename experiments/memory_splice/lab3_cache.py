"""Stage-2 cache for training the segment label and the detail scorer.
Per chunk: per-frame-pair (80 tokens) means of visual-token states at the inputs of the 8 full-attention layers (3,7,...,31) and at layer 8
(output of layer 7 after layer 8 input norm) -> (9, n_framepairs, 4096) half.
Per evicted chunk (train mode): 128 sampled visual tokens with a fixed random 256-d projection of their layer-8 state, later-use score,
and full-KV teacher attention averaged over the NExT-QA questions of the videos present in the stream (each question's attention normalised over all visual tokens)."""
import os, sys, json, time, math, copy, argparse, random
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--mode'); ap.add_argument('--out'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--train', action='store_true'); ap.add_argument('--ntrain', type=int, default=1000)
ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
W = args.window; CH = 16; NS = 128; LAYS = FULL + ['L8']
HK = {'on': False, 'h': None}
def _post7(mod, a, kw, out):
    if HK['on']: HK['h'] = lm.layers[8].input_layernorm((out[0] if isinstance(out, (tuple, list)) else out)[0]).detach()
lm.layers[7].register_forward_hook(_post7, with_kwargs=True)
RP = torch.randn(4096, 256, generator=torch.Generator().manual_seed(0)).to(DEV, torch.bfloat16) / 64
def fp_means(x):   # x (n, 4096) visual tokens of one chunk in order -> per frame-pair means (80 tokens each)
    n = x.shape[0] // 80 * 80; out = [x[:n].float().view(-1, 80, x.shape[1]).mean(1)] if n else []
    if n < x.shape[0]: out.append(x[n:].float().mean(0, keepdim=True))
    return torch.cat(out)
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def stream(S, last, teacher_qs=None, ask_at=None):
    P = S['P']; c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0) if teacher_qs else None
    win = []; evicted = []; feats = []; use = {}; scor = {}; ev_at = {}; g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for k in range(last + 1):
            a, b = S['spans'][k]; m = S['ids'][a:b] == VTOK
            if cA is not None: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; HK['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            feats.append(torch.stack([fp_means(H[li][m]) for li in FULL] + [fp_means(HK['h'][m])]).half().cpu())
            if teacher_qs:
                nv = int(m.sum()); sel = torch.randperm(nv, device=DEV, generator=g)[:NS].sort().values
                scor[k] = dict(sel=sel.cpu(), proj=(HK['h'][m][sel] @ RP).half().cpu())
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            if teacher_qs:
                for kk in pos_in:
                    if kk == k: continue
                    o0, o1 = pos_in[kk]; tot = 0
                    for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                    use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                ks = {x for x, _ in keep}
                for kk, _ in win:
                    if kk not in ks:
                        evicted.append(kk)
                        if teacher_qs:
                            mv = S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK; u = use.pop(kk, torch.zeros(int(mv.numel()), device=DEV))[mv]
                            scor[kk]['use'] = u[scor[kk]['sel'].to(DEV)].float().cpu(); scor[kk]['use_rank'] = (u.argsort().argsort().float() / max(1, len(u) - 1))[scor[kk]['sel'].to(DEV)].cpu()
                apply_keep(cache, win, keep, P); win = keep
            if ask_at and k in ask_at: ev_at[k] = list(evicted)
        tq = None
        if teacher_qs:   # teacher question attention over every visual token in cA
            offA = {}; o = P
            for kk in range(last + 1): offA[kk] = (o, o + S['spans'][kk][1] - S['spans'][kk][0]); o += S['spans'][kk][1] - S['spans'][kk][0]
            vm = torch.cat([S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK for kk in range(last + 1)]); mp = maxpos(S, last); acc = torch.zeros(int(vm.sum()), device=DEV)
            for q in teacher_qs:
                st = snapshot(cA); CAP['on'] = True; CAP['H'] = {}; answer(S, cA, mp, q); CAP['on'] = False; HQ = CAP['H']; restore(cA, st)
                A = 0
                for li in FULL:
                    nq = HQ[li].shape[0]; qv = queries(HQ, li, (mp + 1 + torch.arange(nq, device=DEV)).view(1, 1, -1).expand(3, 1, -1), n=nq)
                    A = A + att(qv, cA.layers[li].keys[:, :, :o]).sum((0, 1))
                a_ = A[P:o][vm]; acc += a_ / a_.sum()
            acc /= len(teacher_qs); o = 0
            for kk in range(last + 1):
                nv = int((S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK).sum())
                if kk in scor: scor[kk]['teacher'] = acc[o:o + nv][scor[kk]['sel'].to(DEV)].cpu(); scor[kk]['teacher_chunk_mass'] = float(acc[o:o + nv].sum())
                o += nv
    return feats, evicted, scor, ev_at
def coverage(s):
    vid_of = []
    for seg in s['segments']: vid_of += [seg['video']] * len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
    T = len(vid_of); chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    return [{v: sum(vid_of[f] == v for f in c) / len(c) for v in set(vid_of[f] for f in c)} for c in chunks]

def att_sum(qv, K):
    rep = qv.shape[1] // K.shape[1]; out = torch.zeros(K.shape[2], device=K.device)
    for h in range(qv.shape[1]):
        lg = (qv[0, h].float() @ K[0, h // rep].float().T) / math.sqrt(qv.shape[-1]); out += torch.softmax(lg, -1).sum(0) / qv.shape[2]; del lg
    return out
def stream_fut(S):
    P = S['P']; nC = len(S['spans']); c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0)
    win = []; use = {}; scor = {}; g = torch.Generator(device=DEV).manual_seed(0); fut = torch.zeros(0, device=DEV); offA = {}; o = P; feats = []
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; m = S['ids'][a:b] == VTOK
            CAP['on'] = True; CAP['H'] = {}; cA = fwd(S, a, b, cA, [k]); CAP['on'] = False; HA = CAP['H']
            CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; HK['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            feats.append(torch.stack([fp_means(H[li][m]) for li in FULL] + [fp_means(HK['h'][m])]).half().cpu())
            offA[k] = (o, o + (b - a)); 
            if k > 0:   # teacher: this chunk's queries over all earlier tokens in the full cache
                A = 0
                for li in FULL: A = A + att_sum(queries(HA, li, S['pos'][:, :, a:b], n=128), cA.layers[li].keys[:, :, :o])
                fut = torch.cat([fut, torch.zeros(o - P - len(fut), device=DEV)]) + A[P:o] / len(FULL)
            o += b - a
            nv = int(m.sum()); sel = torch.randperm(nv, device=DEV, generator=g)[:NS].sort().values
            scor[k] = dict(sel=sel.cpu(), proj=(HK['h'][m][sel] @ RP).half().cpu(), born=k)
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                ks = {x for x, _ in keep}
                for kk, _ in win:
                    if kk not in ks:
                        mv = S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK; u = use.pop(kk, torch.zeros(int(mv.numel()), device=DEV))[mv]
                        scor[kk]['use'] = u[scor[kk]['sel'].to(DEV)].float().cpu(); scor[kk]['use_rank'] = (u.argsort().argsort().float() / max(1, len(u) - 1))[scor[kk]['sel'].to(DEV)].cpu(); scor[kk]['evicted'] = True
                apply_keep(cache, win, keep, P); win = keep
        fut = torch.cat([fut, torch.zeros(o - P - len(fut), device=DEV)])
        for kk in scor:
            o0, o1 = offA[kk]; mv = S['ids'][S['spans'][kk][0]:S['spans'][kk][1]] == VTOK; f_ = fut[o0 - P:o1 - P][mv]
            later = nC - 1 - kk; scor[kk]['fut_mean'] = (f_[scor[kk]['sel'].to(DEV)] / max(1, later)).cpu(); scor[kk]['later_chunks'] = later
    return feats, scor
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]
if args.mode == 'splice':
    ALL = json.load(open(args.samples)); QV = {}
    for x in json.load(open('data/splice_train.json')):
        v = [sg['video'] for sg in x['segments'] if sg['role'] == 'evidence'][0]; QV.setdefault(v, [])
        if x['question'] not in QV[v]: QV[v].append(x['question'])
    if args.train:
        def post_len(x):
            i = [j for j, sg in enumerate(x['segments']) if sg['role'] == 'evidence'][0]; return sum(sg['end'] - sg['start'] for sg in x['segments'][i + 1:])
        ALL = [x for x in ALL if post_len(x) <= 240]; random.Random(0).shuffle(ALL); ALL = ALL[:args.ntrain]
    samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]; recs = []
    for s in samples:
        t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); cov = coverage(s); assert len(cov) == nC
        rec = dict(qid=s['qid'], question=s['question'], ev_chunks=S['ev_chunks'], cov=cov)
        if args.train:
            vids = []
            for c in cov:
                for v, f in c.items():
                    if f >= 0.5 and v in QV and v not in vids: vids.append(v)
            qs = [q for v in vids for q in QV[v][:4]][:16]; rec['teacher_questions'] = qs; rec['question_videos'] = {q: v for v in vids for q in QV[v][:4]}
            feats, evicted, scor, _ = stream(S, nC - 1, teacher_qs=qs)
            rec.update(feats=feats, evicted=evicted, scorer=scor)
        else:
            asks = {}
            for d in [240, 480]:
                k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
                if k < nC: asks[k] = d
            feats, evicted, _, ev_at = stream(S, max(asks) if asks else nC - 1, ask_at=asks)
            rec.update(feats=feats, asks={str(d): dict(chunk=k, evicted=ev_at[k]) for k, d in asks.items()})
        recs.append(rec); print(s['qid'], nC, 'sec', round(time.time() - t0, 1), flush=True); torch.cuda.empty_cache()
    torch.save(recs, args.out)
elif args.mode in ('lvb', 'lvbfut'):
    E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
    Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
    for x in Q: byv.setdefault(x['video'], []).append(x)
    recs = []
    for v in args.videos.split(':'):
        t0 = time.time(); vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
        arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
        chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
        content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
        tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
        metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
        inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
        inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
        S = build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)); nC = len(S['spans'])
        if args.mode == 'lvbfut':
            feats, scor = stream_fut(S); recs.append(dict(video=v, feats=feats, scorer=scor))
        else:
            feats, evicted, _, _ = stream(S, nC - 1)
            recs.append(dict(video=v, chunk_times=[(c[0], c[-1] + 1) for c in chunks], feats=feats, evicted=evicted, questions=byv[v]))
        print(v, nC, 'sec', round(time.time() - t0, 1), flush=True); torch.cuda.empty_cache()
    torch.save(recs, args.out)
elif args.mode == 'qbank':
    E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
    texts = set()
    for f in ['data/splice_train.json', 'data/splice_test.json']:
        for x in json.load(open(f)): texts.add(x['question'])
    for l in open(f'{E}/lvb_mcq76.jsonl'): texts.add(json.loads(l)['question'])
    out = {}
    with torch.no_grad():
        for t in sorted(texts):
            ids = torch.tensor(proc.tokenizer.encode(t, add_special_tokens=False), device=DEV)[None]
            CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; lm(input_ids=ids, use_cache=False); CAP['on'] = False; HK['on'] = False
            out[t] = torch.stack([CAP['H'][li].float().mean(0) for li in FULL] + [HK['h'].float().mean(0)]).half().cpu()
    torch.save(out, args.out); print('questions', len(out))
print('ALL_DONE', flush=True)
