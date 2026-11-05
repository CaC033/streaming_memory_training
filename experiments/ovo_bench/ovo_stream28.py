"""ovo_stream28.py (ovo-28, ideation round 12 card 1, first test: oracle recurrent-state snapshots).
Hypothesis: the DeltaNet recurrent state holds content about the last ~minute only; restoring the state saved right after the evidence
moment (oracle) gives answers this video's end-of-stream state cannot, beyond what another video's state at the same relative time gives.
Phase 'stream': ovo_stream10.py store A stream, unchanged (same seed per video as ovo-08: index of the video in its ovo-08 part list),
  saving the full recurrent + conv states of the 24 DeltaNet layers to disk after selected chunks: (a) chunk ceil(ev_b + 10 s) - 1 for every
  question, (b) every 5 minutes (state after 300 j s), (c) the end, (d) the chunks other videos need as donor. At the question chunk (end of
  video) the full-attention KV that the main reading reads (sink + store + recent window), maxpos and the end states are dumped; the 'main'
  reading is scored in-stream exactly as ovo_stream10 (reading main_stream, used to check the store against ovo-08).
Phase 'answer': rebuilds the end-of-stream cache from the dump (prefix forward to create the cache object, then KV + states set) and scores
  every question with the same store + recent window under these DeltaNet states:
    end_state                  this video's end state (main; must equal main_stream)
    oracle                     this video's snapshot at its evidence end + 10 s
    grid_after                 the first 5-min grid snapshot at or after the evidence end (end state if none before the end)
    other_video_same_fraction  donor video's snapshot at the same relative time fraction as the oracle snapshot
    own_wrong_time             this video's grid snapshot >= 10 min away from the evidence span (random eligible one, seeded by question id)
    other_video_end            donor video's end state (supplementary, = ovo-08 other_state with this donor)
  Donors: the 12 videos sorted longest first; donor = previous video, the first video takes the second (as ovo_stream10 within a part).
Base stream: see ovo_stream10.py / ovo_stream6.py docstrings (store A: later-use score, grouping, real representative + count, M = 8192).
"""
import os, sys, json, time, math, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--phase', required=True, choices=['stream', 'answer'])
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default='', help='comma-separated video_rel list (smoke tests); overrides --part')
ap.add_argument('--vidfile', default='r28_work/videos12.txt', help='the 12 videos of this test (donor ring is built over them)')
ap.add_argument('--seed_vidfile', default='data/lvb_stateswap_videos.txt', help='ovo-08 video list: seed = index of the video in its ovo-08 part')
ap.add_argument('--seed_nparts', type=int, default=6, help='ovo-08 number of parts')
ap.add_argument('--out', required=True, help='output folder')
ap.add_argument('--self_donor', type=int, default=0, help='smoke only: donor = the video itself (other_video_same_fraction must equal oracle)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl')
ap.add_argument('--grid', type=int, default=300, help='grid snapshot spacing (s)')
ap.add_argument('--lag', type=float, default=10.0, help='oracle snapshot at ev_b + lag (s)')
ap.add_argument('--wrong_gap', type=float, default=600.0, help='wrong-time snapshot at least this far from the evidence span (s)')
args = ap.parse_args()
args.cond = 'store'; args.score = 'use'; args.buckets = 0; args.redraw = 0; args.nogroup = 0; args.prompt = 'ours'; args.align = 'end'   # ovo-08 settings
OD = os.path.abspath(args.out); os.makedirs(OD, exist_ok=True); SNAP = f'{OD}/snaps'; os.makedirs(SNAP, exist_ok=True)
if args.videos or args.self_donor: assert 'smoke' in OD, 'smoke runs (--videos / --self_donor) must write under a smoke path'
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/{args.qfile}')]
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t):
    if args.align == 'end': return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # last frame of the last seen chunk is within 1 s before t
    return max(1, int(math.floor(float(t) + 1e-6)))       # chunk k covers [k, k+1) s; visible if k + 1 <= t (at least one chunk)
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
GPU = torch.cuda.get_device_name()
gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
TXT0 = 'The following is a video stream, shown in time order.'

def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out

def dims(w, h, lo=98, hi=112):
    """width, height (multiples of 32) with lo <= tokens <= hi per 2-frame chunk and aspect ratio closest to the source."""
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32

def build_cpu(v):
    qs = byv[v]; x0 = qs[0]; nC = need[v]; W_, H_ = dims(x0['w'], x0['h'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    times = [k + d for k in range(nC) for d in (0.0, 0.5)]   # processor label = mean index / fps = k + 0.25 = midpoint of the two frames
    idx = [min(n - 1, int(round(t * fps))) for t in times]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0); del vr
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nC + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in range(nC)]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[2 * k:2 * k + 2]) for k in range(nC)], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC), (W_, H_)

BR = "\nQuestion: {}\nOptions:\n{}\n\nRespond only with the letter corresponding to your chosen option (e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n"   # OVO-Bench constant.py BR_PROMPT_TEMPLATE
def qofficial(x): return BR.format(x['question'], '; '.join(f'{chr(65 + i)}. {o}' for i, o in enumerate(x['options'])) + ';')
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v

def ask(S, c, mp, x, kv=None, zero_state=False, lin=None):
    """score one question on cache c (optionally with temporary per-layer KV, zeroed DeltaNet state, or another video's DeltaNet state
    lin = {layer: (recurrent, conv)}); cache restored afterwards."""
    st = lin_states(c); orig = kv_of(c)
    if kv is not None: set_kv(c, kv)
    if lin is not None:
        assert not zero_state and set(lin) == set(LIN)
        for i in LIN: assert lin[i][0].shape == st[i][0].shape and lin[i][1].shape == st[i][1].shape, i
        set_lin(c, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in lin.items()})
    if zero_state:
        for i in LIN:
            c.layers[i].recurrent_states = torch.zeros_like(c.layers[i].recurrent_states); c.layers[i].conv_states = torch.zeros_like(c.layers[i].conv_states)
    if args.prompt == 'ours': lg = answer(S, c, mp, qtext(x))[0][:len(x['options'])].float().cpu()
    else:
        sid = torch.tensor(proc.tokenizer.encode(qofficial(x) + S['post'], add_special_tokens=False), device=DEV)
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]; g = model.lm_head(h)[0].float()
        lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()
    set_kv(c, orig); set_lin(c, st)
    return lg

def select(si, ch, sc, cap):
    """boolean mask over candidates si: keep cap entries. buckets=0: global top score. buckets=N (DeltaS 3.3): N equal time spans of the
    candidates' chunk arrival times, equal quota each, highest score first; unused quota filled by the highest remaining scores."""
    keepm = torch.zeros(len(si), dtype=torch.bool, device=DEV)
    if args.buckets <= 0:
        keepm[sc.argsort(descending=True)[:cap]] = True; return keepm
    t0, t1 = float(ch.min()), float(ch.max()) + 1.0; edges = torch.linspace(t0, t1, args.buckets + 1, device=DEV)
    b = torch.bucketize(ch.float(), edges[1:-1], right=True); q = cap // args.buckets
    for j in range(args.buckets):
        ix = (b == j).nonzero().squeeze(1)
        if len(ix): keepm[ix[sc[ix].argsort(descending=True)[:q]]] = True
    left = cap - int(keepm.sum())
    if left > 0:
        rest = (~keepm).nonzero().squeeze(1); keepm[rest[sc[rest].argsort(descending=True)[:left]]] = True
    return keepm
def split(vl, nparts):     # ovo_stream10 part split: greedy by length, longest first; each part sorted longest first
    order = sorted(vl, key=lambda v: (-need[v], v)); load = [0] * nparts; assign = [[] for _ in range(nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
    return [sorted(a, key=lambda v: (-need[v], v)) for a in assign]
REF30 = set(l.strip() for l in open(f'{B}/{args.seed_vidfile}') if l.strip())
SEEDIX = {v: j for a in split([v for v in need if v in REF30], args.seed_nparts) for j, v in enumerate(a)}   # ovo-08 vids.index(v)
V12 = [l.strip() for l in open(f'{B}/{args.vidfile}') if l.strip()]; assert len(V12) == 12 and set(V12) <= REF30, V12
vids = args.videos.split(',') if args.videos else split(V12, args.nparts)[args.part]
ring = sorted(set(V12) | set(vids), key=lambda v: (-need[v], v)) if not args.videos else sorted(vids, key=lambda v: (-need[v], v))
DONOR = {v: v for v in ring} if args.self_donor else {ring[i]: ring[i - 1] if i > 0 else ring[1] for i in range(len(ring))}
def plan_q(x):
    v = x['video_rel']; nC = need[v]; ke = nC - 1                           # state after chunk k has seen [0, k + 1) s
    ko = min(ke, max(0, math.ceil(float(x['ev_b']) + args.lag) - 1))
    grid = [args.grid * j - 1 for j in range(1, nC // args.grid + 1) if args.grid * j - 1 < ke]
    ga = [k for k in grid if k + 1 >= float(x['ev_b'])]; kg = ga[0] if ga else ke
    el = [k for k in grid if k + 1 <= float(x['ev_a']) - args.wrong_gap or k + 1 >= float(x['ev_b']) + args.wrong_gap]
    kw = int(el[np.random.default_rng(int(x['id'])).integers(len(el))]) if el else None
    d = DONOR[v]; nd = need[d]; f = (ko + 1) / nC; kd = min(nd - 1, max(0, int(round(f * nd)) - 1))
    return dict(id=x['id'], video=v, nC=nC, k_end=ke, k_oracle=ko, k_grid=kg, k_wrong=kw, donor=d, k_donor=kd, k_donor_end=nd - 1, frac=round(f, 5),
                ev_a=x['ev_a'], ev_b=x['ev_b'], duration=x['duration'], age=round(float(x['duration']) - float(x['ev_b']), 2), grid=grid)
HASEV = lambda x: x.get('ev_a') is not None and x.get('ev_b') is not None
PL = {x['id']: plan_q(x) for v in ring for x in byv[v] if HASEV(x)}
SK = {v: set() for v in ring}
for p in PL.values():
    SK[p['video']] |= {p['k_end'], p['k_oracle'], p['k_grid']} | set(p['grid']) | ({p['k_wrong']} if p['k_wrong'] is not None else set())
    SK[p['donor']] |= {p['k_donor'], p['k_donor_end']}
for v in ring: SK[v].add(need[v] - 1)
if args.part == 0: json.dump(dict(plan=list(PL.values()), donor=DONOR, seedix={v: SEEDIX[v] for v in ring}, snapk={v: sorted(SK[v]) for v in ring}), open(f'{OD}/plan_{args.phase}.json', 'w'))
print('phase', args.phase, 'videos', vids, 'seedix', [SEEDIX[v] for v in vids], 'snapshots', {v: len(SK[v]) for v in vids}, flush=True)
SX = ThreadPoolExecutor(2)
def tsave(obj, f): torch.save(obj, f + '.tmp'); os.replace(f + '.tmp', f)
def save_state(v, k, st): tsave(st, f'{SNAP}/{v}/s{k}.pt'); return k
def clean(f):      # drop a truncated last line left by a kill, so appended records stay one per line
    if os.path.exists(f):
        b = open(f, 'rb').read()
        if b and not b.endswith(b'\n'): open(f, 'wb').write(b[:b.rfind(b'\n') + 1])
clean(f'{OD}/{args.phase}_p{args.part}.jsonl'); fo = open(f'{OD}/{args.phase}_p{args.part}.jsonl', 'a')
def wall(rs): fo.write(''.join(json.dumps(r) + '\n' for r in rs)); fo.flush()

def run_video(v, S, wh):
    seed = args.seed * 100003 + SEEDIX[v]; torch.manual_seed(seed); gen.manual_seed(seed)   # ovo-08 seed: same store as ovo-08
    os.makedirs(f'{SNAP}/{v}', exist_ok=True); SKv = SK[v]; SAVES.clear(); dumped = False
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = INF if args.cond == 'full' else (args.M - P if args.cond == 'window' else args.recent)
    t0 = time.time()
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); H23 = {}; ngroups = []; nvt = []; dsc = torch.zeros(P, device=DEV)
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = args.cond == 'store'; CAP['H'] = {}
            need_drift = args.cond == 'deltas' or (args.cond == 'store' and args.score == 'drift')
            if need_drift: Sb = {i: cache.layers[i].recurrent_states.clone() for i in LIN}   # state after the previous chunk (or the text prefix)
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            if k in SKv: SAVES.append(SX.submit(save_state, v, k, {i: (cache.layers[i].recurrent_states.cpu(), cache.layers[i].conv_states.cpu()) for i in LIN}))   # ovo-28 snapshot
            drift = 0.0
            if need_drift:   # DeltaS eq. 3: mean over linear-attention layers of ||S_after - S_before||_F / ||S_before||_F
                drift = float(torch.stack([(cache.layers[i].recurrent_states.float() - Sb[i].float()).norm() / Sb[i].float().norm().clamp_min(1e-12) for i in LIN]).mean()); del Sb
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            dsc = torch.cat([dsc, torch.full((L,), min(drift, 1e9), device=DEV)])
            if args.cond == 'store':
                H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
                use += tot * ((kind == 2) & (chk != k)).float()
            # eviction: oldest recent chunks leave the recent region until it fits (kind 3 = dropped)
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                if args.cond == 'window': keep &= ~m; kind[m] = 3
                elif args.cond == 'random': kind[m] = 1; score[m] = torch.rand(int(m.sum()), generator=gen, device=DEV)
                elif args.cond == 'deltas': kind[m] = 1; score[m] = dsc[m]
                else: kind[m] = 4; score[m] = use[m]                 # pending: whole chunk kept, later-use frozen at eviction
            if args.cond == 'store':
                while int(keep.sum()) > args.M and bool((kind == 4).any()):
                    kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
                    mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = [torch.tensor([i], device=DEV) for i in range(len(lv))] if args.nogroup else group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                    kind[m] = 3; keep[mi] = False
                    for g in G:
                        r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                        score[r] = uv[g].sum() if args.score == 'use' else dsc[r] + 1e-6 * len(g)   # drift: chunk score, larger groups first within a chunk
            if args.cond in ('random', 'store', 'deltas'):
                cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum())); st_ = (kind == 1) & keep
                if int(st_.sum()) > cap_:
                    si = st_.nonzero().squeeze(1)
                    if args.cond == 'random' and args.redraw: score[si] = torch.rand(len(si), generator=gen, device=DEV)
                    keep[si[~select(si, chk[si], score[si], cap_)]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv, dsc = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki], dsc[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)   # free grouping inputs of chunks no longer pending
            if args.cond != 'full': assert len(kind) <= args.M, (len(kind), args.M)
            for x in at.get(k, []):
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                ist = (kind == 1) | (kind == 4); nst = int(ist.sum()); nrec = int((kind == 2).sum())
                if not dumped:     # end-of-stream answer context: exactly the KV the main reading reads + the end states
                    assert k == nC - 1 and k in SKv
                    tsave(dict(video=v, k=k, K=[cache.layers[li].keys.cpu() for li in FULL], V=[cache.layers[li].values.cpu() for li in FULL], mp=mp, post=S['post'],
                               pre_ids=S['ids'][:P].cpu(), pre_pos=S['pos'][:, :, :P].cpu(), kind=kind.cpu(), pos=pos.cpu(), n_store=nst, n_recent=nrec, P=P,
                               lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}), f'{SNAP}/{v}/end.pt'); dumped = True
                lg = ask(S, cache, mp, x); pred = int(lg.argmax())
                wall([dict(kind='q', gpu=GPU, reading='main_stream', id=x['id'], task=x['task'], video=v, realtime=x['realtime'], nvis=k + 1, full_tokens=full_tok,
                           n_prefix=P, n_recent=nrec, n_store=nst, n_read=len(kind), seedix=SEEDIX[v], logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'],
                           correct=int(pred == x['gt']))])
    t1 = time.time(); ks = sorted(f.result() for f in SAVES); assert set(ks) == SKv, (sorted(SKv - set(ks)), v)
    assert dumped
    if not all(98 <= t <= 112 for t in vis_tok): print('WARN visual tokens per chunk outside 98-112', v, min(vis_tok), max(vis_tok), flush=True)
    wall([dict(kind='video', cond=args.cond, M=args.M, video=v, chunks=nC, wh=list(wh), P=P, vis_tok_mean=float(np.mean(vis_tok)), sec_stream=round(t1 - t0, 1),
               sec_per_chunk=round((t1 - t0) / nC, 3), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1), n_snapshots=len(ks), gpu=GPU, seedix=SEEDIX[v],
               groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None)])
    open(f'{SNAP}/{v}/DONE', 'w').write('ok\n')
    del cache; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
SAVES = []

if args.phase == 'stream':
    todo = [v for v in vids if not os.path.exists(f'{SNAP}/{v}/DONE')]
    print('stream todo', todo, flush=True)
    ex = ThreadPoolExecutor(1); fut = {}
    def prefetch(j):
        if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, todo[j])
    prefetch(0)
    for j, v in enumerate(todo):
        Bc, wh = fut.pop(v).result(); prefetch(j + 1)
        S = build_gpu(Bc); del Bc
        run_video(v, S, wh)
        print(j + 1, '/', len(todo), v, 'chunks', len(S['spans']), flush=True); del S

if args.phase == 'answer':
    have_r = {}
    if os.path.exists(f'{OD}/answer_p{args.part}.jsonl'):
        for l in open(f'{OD}/answer_p{args.part}.jsonl'):
            try: r = json.loads(l)
            except Exception: continue
            if r.get('kind') == 'q': have_r.setdefault(r['id'], set()).add(r['reading'])
    need_r = lambda i: {'end_state', 'oracle', 'grid_after', 'other_video_same_fraction', 'other_video_end'} | ({'own_wrong_time'} if PL[i]['k_wrong'] is not None else set())
    have = {i for i, rs in have_r.items() if i in PL and need_r(i) <= rs}   # a question is done only when all its readings are present
    SC = {}
    def snap(v, k):
        key = (v, k)
        if key not in SC:
            if len(SC) > 40: SC.clear()
            SC[key] = torch.load(f'{SNAP}/{v}/s{k}.pt', weights_only=False)
        return SC[key]
    for v in vids:
        qs = [x for x in sorted(byv[v], key=lambda x: x['id']) if HASEV(x) and x['id'] not in have]
        if not qs: continue
        assert os.path.exists(f'{SNAP}/{v}/DONE') and os.path.exists(f'{SNAP}/{DONOR[v]}/DONE'), v
        D = torch.load(f'{SNAP}/{v}/end.pt', weights_only=False)
        assert int((D['pre_ids'] == VTOK).sum()) == 0 and len(D['pre_ids']) == D['P']
        with torch.no_grad():
            e = model.get_input_embeddings()(D['pre_ids'].to(DEV)[None])
            cache = lm(inputs_embeds=e, position_ids=D['pre_pos'].to(DEV), past_key_values=None, use_cache=True).past_key_values   # as fwd(S, 0, P, None)
            assert all(cache.layers[li].keys.shape[2] == D['P'] for li in FULL)
            for j, li in enumerate(FULL): cache.layers[li].keys = D['K'][j].to(DEV); cache.layers[li].values = D['V'][j].to(DEV)
            set_lin(cache, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in D['lin'].items()})
            end_own = snap(v, D['k'])
            for i in LIN: assert torch.equal(end_own[i][0], D['lin'][i][0]) and torch.equal(end_own[i][1], D['lin'][i][1])
            S = dict(post=D['post']); mp = D['mp']
            for x in qs:
                p = PL[x['id']]; d = p['donor']
                reads = [('end_state', None, D['k'], v), ('oracle', snap(v, p['k_oracle']), p['k_oracle'], v), ('grid_after', snap(v, p['k_grid']), p['k_grid'], v),
                         ('other_video_same_fraction', snap(d, p['k_donor']), p['k_donor'], d), ('other_video_end', snap(d, p['k_donor_end']), p['k_donor_end'], d)]
                if p['k_wrong'] is not None: reads.append(('own_wrong_time', snap(v, p['k_wrong']), p['k_wrong'], v))
                out = []
                for name, lin, ks_, src in reads:
                    lg = ask(S, cache, mp, x, lin=lin); pred = int(lg.argmax())
                    out.append(dict(kind='q', gpu=GPU, reading=name, id=x['id'], task=x['task'], video=v, state_video=src, state_k=ks_, state_t=ks_ + 1,
                                    logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(D['K'][0].shape[2]),
                                    **{kk: p[kk] for kk in ('nC', 'k_oracle', 'k_grid', 'k_wrong', 'donor', 'k_donor', 'frac', 'ev_a', 'ev_b', 'duration', 'age')}))
                wall(out)
        print('answered', v, len(qs), flush=True); del cache, D; SC.clear(); torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
