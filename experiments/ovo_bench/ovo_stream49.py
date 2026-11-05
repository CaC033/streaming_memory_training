"""ovo_stream49.py (ovo-49): ovo_stream47.py run with --nseg 0 (original store A, no anchors) and three more readings of the ovo-18 record
on the same stream, same KV assembly as a_rec (r49_text.py):
  a_rec_nh  line-start 'From mm:ss to mm:ss: ' removed only (= ovo-21 'notime'; in-body times stay)
  a_rec_nt  every video time removed (line start + all in-body mm:ss / h:mm:ss expressions; on-screen clock readings kept)
  a_rec_tc  each line keeps its line-start span plus only the sentences that contain an in-body video time
Rows of these readings carry n_text (record token count) and n_vt (in-body video-time tokens in the record text read).
Everything else is unchanged from ovo_stream47.py.
"""
"""ovo_stream47.py (ovo-47): ovo_stream46.py on the full LVBench (103 videos) with the ovo-18 saved 2K text record read on top.
Readings per question (same stream; a and b go through the same KV assembly as in ovo-46):
  a      with time anchors, visual only            a_rec  with time anchors + record
  b      anchors removed, visual only              b_rec  anchors removed + record
  a_stream  as streamed (resume marker, KV order of the live cache)
Record = results/<--recdir>/<video>.json (ovo-18 mechanical record, field 'record'), cut to the question time (lines whose span ends
<= k + 1 s; same rule as ovo-20/21/22), placed as text after the visual entries and before the question, beyond the budget (+2K), with the
ovo-18 header 'Notes written while watching earlier parts of the video:' (exactly ovo_stream18 ask(notes=...)). Shuffled / other-video
anchor readings (c, d) are still available via --readings but not used in ovo-47.
"""
"""ovo_stream46.py (ovo-46): store A (ovo_stream3/4/6 grouped main rule, same per-video seed as the LVBench 54.6 run via --seed_index)
plus bounded TIME ANCHORS inside the same M per full-attention layer.
When a pending chunk is grouped, store A keeps only representatives of its visual tokens and drops its non-visual tokens (the model's own
'<k+0.25 seconds>' timestamp text + vision start/end). Here, the time axis is cut into at most --nseg segments of W chunks (W starts at 1 and
doubles when a new chunk falls in segment >= nseg; on doubling, each merged segment keeps the anchor with the higher chunk score). Each
segment keeps the non-visual tokens of ONE grouped chunk: the one with the highest chunk retention score (sum of the later-use of its visual
tokens, the same later-use that ranks store entries). Anchor tokens keep their original KV and positions in all 8 full-attention layers
(the cache keep-mask is shared by all full layers) and count against M (visual store entries are trimmed to M - prefix - recent - pending -
anchors). --nseg 0 reproduces the original store A exactly.
Readings per question (same stream, only the full-attention KV read at answer time differs):
  a  as streamed (with anchors)
  b  anchors removed
  c  anchors shuffled across segments: the anchor tokens of segment pi(j) are re-rotated (rerope) to the positions of anchor j
     (pi = random derangement per question; text part aligned at the vision-start token, vision-end aligned to vision-end)
  d  another video's anchors: the previous video of this part (its final anchor set, time order), mapped by time rank to this video's
     anchors (linspace over ranks when counts differ), re-rotated to this video's anchor positions in the same way.
     The first video of a part is stashed (CPU) and read after the second video has finished; if that is lost (preemption) it is re-streamed
     at the end with the second video's anchors.
--attn 1: for questions whose text states a clock time, attention of the clock-time tokens of the question (8 full layers x 16 heads,
  exact causal softmax over cache + question prefix) to cache entries whose chunk time is within +-15 s of the stated time; readings a, b
  (and the single reading of --cond full).
"""
import os, sys, json, time, math, re, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--cond', default='store', choices=['store', 'full'])
ap.add_argument('--M', type=int, default=8192)
ap.add_argument('--recent', type=int, default=1024)
ap.add_argument('--nseg', type=int, default=48, help='max anchor segments; 0 = original store A (no anchors)')
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--vidjson', required=True, help='json list of video_rel to run (split into parts)')
ap.add_argument('--seed_index', required=True, help='json {video: index in its ovo-03 part list}')
ap.add_argument('--videos', default='', help='comma list (smoke); overrides parts; output path must contain smoke')
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default='data/lvb_full_stream.jsonl')
ap.add_argument('--attn', type=int, default=1)
ap.add_argument('--checks', type=int, default=0, help='smoke: extra readings c_ident / d_self that must equal a')
ap.add_argument('--readings', default='a,b,a_rec,b_rec')
ap.add_argument('--recdir', default='lvb_s18/rec', help='saved record folder under ovo_bench/results (ovo-18)')
args = ap.parse_args()
args.prompt = 'ours'; args.align = 'end'; args.buckets = 0
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); os.makedirs(OD, exist_ok=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, fwd, build_gpu, answer, maxpos, CAP, FULL, VTOK, VEND, VSTART, LET, LETTERS, DEV, queries, apply_rotary_pos_emb
from memc3 import _rope
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'); import r49_text
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
torch.manual_seed(args.seed)
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = [json.loads(l) for l in open(f'{B}/{args.qfile}')]
SIDX = json.load(open(args.seed_index))
RD = set(args.readings.split(','))
byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # --align end, as the LVBench store-A runs
need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
for x in Q: assert LETTERS[x['gt']] == x['gt_letter'] and len(x['options']) <= len(LETTERS)
if args.videos:
    assert 'smoke' in OUT, 'smoke runs (--videos) must write under a smoke path'
    vids = args.videos.split(',')
else:
    keepv = json.load(open(args.vidjson)); need_ = {v: need[v] for v in keepv}
    order = sorted(need_, key=lambda v: (-need_[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need_[v]
    vids = assign[args.part]
vids = sorted(vids, key=lambda v: (-need[v], v))
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
INF = 10 ** 9
gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
TXT0 = 'The following is a video stream, shown in time order.'
CLK = r"\b\d{1,2}:\d{2}(:\d{2})?\b"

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

FP = {}
def build_cpu(v):
    qs = byv[v]; x0 = qs[0]; nC = need[v]; W_, H_ = dims(x0['w'], x0['h'])
    vr = VideoReader(x0['video'], ctx=dcpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    times = [k + d for k in range(nC) for d in (0.0, 0.5)]   # processor label = mean index / fps = k + 0.25 = midpoint of the two frames
    idx = [min(n - 1, int(round(t * fps))) for t in times]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0); del vr
    import hashlib; FP[v] = hashlib.md5(arr.reshape(len(arr), -1).sum(1, dtype=np.int64).tobytes()).hexdigest()   # decoded-frame fingerprint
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

def rerope(K, p_from, p_to):
    """K (1, h, n, d) already rotated at 3-D positions p_from (3, n); rotate to p_to (3, n). RoPE angle is linear in position per dim."""
    delta = (p_to - p_from).view(3, 1, -1)
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), delta)
    _, Kn = apply_rotary_pos_emb(K.float(), K.float(), cos, sin)
    return Kn.to(K.dtype)
def rot(K, p):
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), p.view(3, 1, -1))
    return apply_rotary_pos_emb(K.float(), K.float(), cos, sin)[1]

with torch.no_grad():   # self-test: re-rotation is invertible and identity at zero shift
    _K = torch.randn(1, 4, 50, 256, device=DEV, dtype=torch.bfloat16); _p = torch.randint(0, 5000, (3, 50), device=DEV); _q = torch.randint(0, 5000, (3, 50), device=DEV)
    _e0 = float((rerope(_K, _p, _p) - _K).abs().max()); _e1 = float((rerope(rerope(_K.float(), _p, _q), _q, _p) - _K.float()).abs().max())
    _e2 = float((rerope(rot(_K.float(), _p), _p, _q) - rot(_K.float(), _q)).abs().max())
    print('rerope self-test: identity %.2e, round-trip %.2e, direct %.2e' % (_e0, _e1, _e2), flush=True); assert _e0 < 1e-2 and _e1 < 5e-2 and _e2 < 5e-2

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


def clock_of(qtext_):
    """all clock times stated in the question: (list of (start, end) char spans, earliest second, latest second)."""
    ms = list(re.finditer(CLK, qtext_))
    if not ms: return None
    secs = []
    for m in ms:
        p = [int(t) for t in m.group(0).split(':')]
        secs.append(p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1])
    return [(m.start(), m.end()) for m in ms], min(secs), max(secs)

def ask(S, c, mp, x, kv=None, ent_chk=None, notes=''):
    """score one question on cache c with optional temporary per-layer KV; cache restored afterwards.
    If ent_chk (chunk index per cache entry of the KV read) is given and the question states a clock time, also returns the attention of the
    clock-time tokens to entries within +-15 s of that time."""
    st = lin_states(c); orig = kv_of(c)
    if kv is not None: set_kv(c, kv)
    nC_ = c.layers[FULL[0]].keys.shape[2]
    q = qtext(x); full = '\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post']
    ck = clock_of(x['question']) if (ent_chk is not None and not notes) else None
    CAP['on'] = ck is not None; CAP['H'] = {}
    lg = answer(S, c, mp, notes + q)[0][:len(x['options'])].float().cpu()
    CAP['on'] = False
    att = None
    if ck is not None:
        enc = proc.tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        sid = proc.tokenizer.encode(full, add_special_tokens=False)
        spans, sec, sec2 = ck                        # +1: the '\n' prefix
        tix = [j for j, (o0, o1) in enumerate(enc['offset_mapping']) if any(o1 > cs + 1 and o0 < ce + 1 for cs, ce in spans)]
        if enc['input_ids'] == sid and tix and c.layers[FULL[0]].keys.shape[2] == nC_ + len(sid):
            near = (ent_chk >= sec - 15) & (ent_chk <= sec2 + 15) & (ent_chk >= 0)   # chunk k covers [k, k+1) s
            vis_near = near & ent_isv_cur[0]
            per = []
            for li in FULL:
                at_ = lm.layers[li].self_attn; h = CAP['H'][li]; sel = torch.tensor(tix, device=DEV)
                qq, _ = torch.chunk(at_.q_proj(h[sel]).view(len(tix), -1, at_.head_dim * 2), 2, dim=-1)
                qq = at_.q_norm(qq).transpose(0, 1)[None]
                pp = (mp + 1 + sel).view(1, 1, -1).expand(3, 1, -1)
                cos, sin = lm.rotary_emb(h[None, sel], pp); qq, _ = _rope(qq, qq, cos, sin)
                K = c.layers[li].keys[0]; kvh = K.shape[0]; nh = qq.shape[1]; rep = nh // kvh; ns = len(tix)
                q_ = qq[0].reshape(kvh, rep, ns, -1).reshape(kvh, rep * ns, -1)
                sc = (q_.to(K.dtype) @ K.transpose(-1, -2)).float() / math.sqrt(K.shape[-1])     # (kvh, rep*ns, N)
                lim = (nC_ + sel).repeat(rep).view(1, -1, 1)                                       # causal: keys <= own index
                ar = torch.arange(K.shape[1], device=DEV).view(1, 1, -1)
                sc = sc.masked_fill(ar > lim, float('-inf')); pr = torch.softmax(sc, -1)
                m_cache = pr[..., :nC_].sum(-1).mean(); m_near = pr[..., :nC_][..., near].sum(-1).mean(); m_vn = pr[..., :nC_][..., vis_near].sum(-1).mean()
                per.append([float(m_cache), float(m_near), float(m_vn)])
                del sc, pr
            per = np.array(per)
            att = dict(sec=sec, sec2=sec2, ntok=len(tix), n_near=int(near.sum()), n_vis_near=int(vis_near.sum()), n_entries=int(nC_),
                       cache=round(float(per[:, 0].mean()), 5), near=round(float(per[:, 1].mean()), 6), vis_near=round(float(per[:, 2].mean()), 6),
                       near_by_layer=[round(float(t), 6) for t in per[:, 1]])
        else:
            att = dict(sec=sec, fail=1)
    CAP['H'] = {}
    set_kv(c, orig); set_lin(c, st)
    return lg, att
ent_isv_cur = [None]

def rows(reading):
    out = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: r = json.loads(l)
            except Exception: continue
            if r.get('kind') == 'q' and r['reading'] == reading: out.add(r['id'])
    return out
MAIN = 'a_stream' if args.cond == 'store' else 'full'   # written last for each question (resume marker)
DONE = rows(MAIN); DONE_D = rows('d') | rows('d_na'); fo = open(OUT, 'a')
DON = f'{OD}/anchors_{os.path.basename(OUT)[:-6]}'
if 'd' in RD: os.makedirs(DON, exist_ok=True)
def w(r): fo.write(json.dumps(r) + '\n'); fo.flush()
def wall(rs): fo.write(''.join(json.dumps(r) + '\n' for r in rs)); fo.flush()   # one write per question, main reading last

def anchor_list(kind, chk, tok):
    ai = (kind == 5).nonzero().squeeze(1)
    if len(ai) == 0: return []
    out = []
    for c_ in torch.unique(chk[ai]).tolist():
        t = ai[chk[ai] == c_]
        pre = t[tok[t] != VEND]; end = t[tok[t] == VEND]
        vs = pre[tok[pre] == VSTART]
        assert len(vs) == 1 and len(end) == 1, ('anchor structure', c_, tok[t].tolist())
        out.append(dict(chk=c_, pre=pre, end=end, vs=vs))
    return out

def moved_kv(cache, keep_i, src, tgt, pos):
    """KV for all full layers: cache entries keep_i plus, for each (s, t) pair, the anchor tokens of s re-rotated to the positions of t.
    src: list of (K-list per layer, V-list, pos (3,n), parts) where parts = (pre local idx, vs local idx, end local idx)."""
    kv = {}; ents = []
    for j, li in enumerate(FULL):
        Kc, Vc = cache.layers[li].keys, cache.layers[li].values
        Ks = [Kc[:, :, keep_i]]; Vs = [Vc[:, :, keep_i]]
        for (Ksrc, Vsrc, psrc, (pre, vs, end)), (tpre_vs_pos, tend_pos) in zip(src, tgt):
            pnew = psrc.clone()
            pnew[:, pre] = psrc[:, pre] + (tpre_vs_pos.view(3) - psrc[:, vs].reshape(3)).view(3, 1)
            pnew[:, end] = tend_pos.reshape(3, 1).expand(3, len(end))
            Ks.append(rerope(Ksrc[j], psrc, pnew)); Vs.append(Vsrc[j])
        kv[li] = (torch.cat(Ks, 2), torch.cat(Vs, 2))
    return kv

def anchor_src_from_cache(cache, a, pos, tok):
    t = torch.cat([a['pre'], a['end']]); n_pre = len(a['pre'])
    pre = torch.arange(n_pre, device=DEV); end = torch.arange(n_pre, len(t), device=DEV)
    vs = (tok[a['pre']] == VSTART).nonzero().squeeze(1)
    K = [cache.layers[li].keys[:, :, t] for li in FULL]; V = [cache.layers[li].values[:, :, t] for li in FULL]
    return (K, V, pos[:, t], (pre, vs, end))

def snapshot_anchors(cache, kind, chk, pos, tok, v):
    al = anchor_list(kind, chk, tok); out = []
    for a in al:
        K, V, p, parts = anchor_src_from_cache(cache, a, pos, tok)
        out.append(dict(chk=a['chk'], K=[k.cpu() for k in K], V=[x.cpu() for x in V], pos=p.cpu(), parts=[t.cpu() for t in parts],
                        tok=tok[torch.cat([a['pre'], a['end']])].cpu()))
    return dict(video=v, anchors=out)
def donor_src(snap):
    return [([k.to(DEV) for k in d['K']], [x.to(DEV) for x in d['V']], d['pos'].to(DEV), tuple(t.to(DEV) for t in d['parts'])) for d in snap['anchors']]

def margin(lg, gt):
    o = torch.cat([lg[:gt], lg[gt + 1:]]); return float(lg[gt] - o.max())

NOTE_HEAD = 'Notes written while watching earlier parts of the video:\n'   # ovo_stream18 / 19 / 22
RECD = f'{B}/results/{args.recdir}'
def rec_at(v, k):
    """ovo_stream19/22 rec_at: saved record lines whose time span ends <= k + 1 s."""
    R_ = json.load(open(f'{RECD}/{v}.json')); assert R_['video'] == v and R_['mode'] == 2; keep = []
    for ln in R_['record'].split('\n'):
        m_ = re.match(r'From (\d+):(\d+) to (\d+):(\d+):', ln)
        if m_ and int(m_[3]) * 60 + int(m_[4]) <= k + 1: keep.append(ln)
    return '\n'.join(keep), R_
def ntext(notes, x):
    qq = qtext(x)
    return len(proc.tokenizer.encode('\n' + notes + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))

def read_d(S, cache, mp, x, kind, chk, pos, tok, donor, base, extra0):
    al = anchor_list(kind, chk, tok)
    if donor is None or len(donor['anchors']) == 0 or len(al) == 0:
        return dict(base, reading='d_na', **extra0)
    dsrc = donor_src(donor); nd = len(dsrc); na = len(al)
    ridx = torch.linspace(0, nd - 1, na).round().long().tolist() if na > 1 else [nd - 1]
    keep_i = (kind != 5).nonzero().squeeze(1)
    tgt = [(pos[:, a['vs'][0]], pos[:, a['end'][0]]) for a in al]
    kv = moved_kv(cache, keep_i, [dsrc[r] for r in ridx], tgt, pos)
    lg, _ = ask(S, cache, mp, x, kv=kv)
    dtok = sum(int(len(dsrc[r][2][0])) for r in ridx)
    return dict(base, reading='d', donor=donor['video'], donor_n_anchor=nd, n_anchor_tok_read=dtok, logits=[round(float(t), 4) for t in lg],
                pred=int(lg.argmax()), gt=x['gt'], correct=int(int(lg.argmax()) == x['gt']), margin=round(margin(lg, x['gt']), 4), **extra0)

def run_video(v, S, wh, donor, only_d=False, stash=None):
    vi = vids.index(v)
    seed = args.seed * 100003 + int(SIDX[v]); torch.manual_seed(seed); gen.manual_seed(seed)   # same per-video seed as the ovo-03 store-A run
    qs = sorted(byv[v], key=lambda x: x['realtime']); at = {}
    for x in qs: at.setdefault(nvis(x['realtime']) - 1, []).append(x)
    nC = len(S['spans']); P = S['P']; ids = S['ids']
    vis_tok = [int((ids[a:b] == VTOK).sum()) for a, b in S['spans']]; chunk_tok = [b - a for a, b in S['spans']]
    WN = INF if args.cond == 'full' else args.recent
    t0 = time.time(); W = 1; anc = {}   # anc: segment -> (chunk, score)
    nq_done = 0
    with torch.no_grad():
        cache = fwd(S, 0, P, None)
        kind = torch.zeros(P, dtype=torch.int8, device=DEV); chk = torch.full((P,), -1, dtype=torch.long, device=DEV)
        score = torch.zeros(P, device=DEV); cnt = torch.ones(P, dtype=torch.long, device=DEV); use = torch.zeros(P, device=DEV)
        pos = S['pos'][:, 0, :P].clone(); isv = torch.zeros(P, dtype=torch.bool, device=DEV); tok = ids[:P].clone(); H23 = {}; ngroups = []; nvt = []
        for k in range(nC):
            a, b = S['spans'][k]
            CAP['on'] = args.cond == 'store'; CAP['H'] = {}
            cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
            kind = torch.cat([kind, torch.full((L,), 2, dtype=torch.int8, device=DEV)]); chk = torch.cat([chk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            score = torch.cat([score, torch.zeros(L, device=DEV)]); cnt = torch.cat([cnt, torch.ones(L, dtype=torch.long, device=DEV)])
            use = torch.cat([use, torch.zeros(L, device=DEV)]); pos = torch.cat([pos, S['pos'][:, 0, a:b]], 1); isv = torch.cat([isv, ids[a:b] == VTOK])
            tok = torch.cat([tok, ids[a:b]])
            if args.cond == 'store':
                H = CAP['H']; H23[k] = H[23][ids[a:b] == VTOK].clone(); tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=args.nq), cache.layers[li].keys).sum((0, 1))
                use += tot * ((kind == 2) & (chk != k)).float()
            keep = torch.ones(len(kind), dtype=torch.bool, device=DEV)
            while True:
                rec = kind == 2; rchunks = torch.unique(chk[rec])
                if int(rec.sum()) <= WN or len(rchunks) <= 1: break
                kk = int(rchunks.min()); m = rec & (chk == kk)
                kind[m] = 4; score[m] = use[m]                 # pending: whole chunk kept, later-use frozen at eviction
            if args.cond == 'store':
                while int(keep.sum()) > args.M and bool((kind == 4).any()):
                    kk = int(chk[kind == 4].min()); m = (kind == 4) & (chk == kk)
                    mi = m.nonzero().squeeze(1); lv = mi[isv[mi]]; uv = use[lv]; Hk = H23.pop(kk); G = group(Hk); ngroups.append(len(G)); nvt.append(len(lv))
                    kind[m] = 3; keep[mi] = False
                    for g in G:
                        r = lv[g[uv[g].argmax()]]; kind[r] = 1; keep[r] = True; cnt[r] = len(g)
                        score[r] = uv[g].sum()
                    if args.nseg > 0:                          # ---- time anchor of this chunk's segment
                        nv = mi[~isv[mi]]; csc = float(uv.sum())
                        while kk // W >= args.nseg:             # segment width doubles; merged segments keep the higher-score anchor
                            W *= 2; new = {}
                            for sg, (c_, s_) in anc.items():
                                ns_ = c_ // W
                                if ns_ not in new or s_ > new[ns_][1]:
                                    if ns_ in new: mo = (kind == 5) & (chk == new[ns_][0]); kind[mo] = 3; keep[mo] = False
                                    new[ns_] = (c_, s_)
                                else:
                                    mo = (kind == 5) & (chk == c_); kind[mo] = 3; keep[mo] = False
                            anc = new
                        sg = kk // W
                        if sg not in anc or csc > anc[sg][1]:
                            if sg in anc: mo = (kind == 5) & (chk == anc[sg][0]); kind[mo] = 3; keep[mo] = False
                            kind[nv] = 5; keep[nv] = True; anc[sg] = (kk, csc)
                cap_ = max(0, args.M - P - int((kind == 2).sum()) - int(((kind == 4) & keep).sum()) - int(((kind == 5) & keep).sum())); st_ = (kind == 1) & keep
                if int(st_.sum()) > cap_:
                    si = st_.nonzero().squeeze(1)
                    keep[si[~select(si, chk[si], score[si], cap_)]] = False
            if not bool(keep.all()):
                ki = keep.nonzero().squeeze(1)
                for li in FULL:
                    Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, ki]; Lr.values = Lr.values[:, :, ki]
                kind, chk, score, cnt, use, pos, isv, tok = kind[ki], chk[ki], score[ki], cnt[ki], use[ki], pos[:, ki], isv[ki], tok[ki]
            assert int(kind.eq(3).sum()) == 0 and cache.layers[FULL[0]].keys.shape[2] == len(kind)
            for kk in [c for c in H23 if not bool(((chk == c) & ((kind == 2) | (kind == 4))).any())]: H23.pop(kk)
            if args.cond != 'full': assert len(kind) <= args.M, (len(kind), args.M)
            for x in at.get(k, []):
                if only_d:
                    if x['id'] in DONE_D: continue
                elif x['id'] in DONE: continue
                mp = maxpos(S, k); full_tok = P + sum(chunk_tok[:k + 1])
                nanc_tok = int((kind == 5).sum()); al = anchor_list(kind, chk, tok)
                base = dict(kind='q', cond=args.cond, nseg=args.nseg, M=args.M, id=x['id'], task=x['task'], video=v, realtime=x['realtime'], nvis=k + 1,
                            full_tokens=full_tok, n_prefix=P, n_recent=int((kind == 2).sum()), n_pending=int((kind == 4).sum()), n_vis_store=int((kind == 1).sum()),
                            n_anchor=len(al), n_anchor_tok=nanc_tok, W=W, n_total=len(kind), seed=seed)
                if only_d:
                    w(read_d(S, cache, mp, x, kind, chk, pos, tok, donor, base, {})); continue
                out = []
                def rec_(name, lg, attd=None, **ex):
                    r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=int(lg.argmax()), gt=x['gt'],
                             correct=int(int(lg.argmax()) == x['gt']), margin=round(margin(lg, x['gt']), 4), **ex)
                    if attd is not None: r['att'] = attd
                    out.append(r)
                ent_isv_cur[0] = isv
                lg_a, at_a = ask(S, cache, mp, x, kv=None, ent_chk=chk if (args.attn and args.cond == 'full') else None)   # as streamed
                if args.cond == 'store':
                    keep_i = (kind != 5).nonzero().squeeze(1)
                    srcs = [anchor_src_from_cache(cache, a_, pos, tok) for a_ in al]
                    tgt = [(pos[:, a_['vs'][0]], pos[:, a_['end'][0]]) for a_ in al]
                    # reading a = the same anchors through the same KV assembly as c and d (other entries first, anchor block appended,
                    # identity mapping), so that a, b, c, d differ only in the anchor block (cache order alone moves bf16 logits ~0.125)
                    kva = moved_kv(cache, keep_i, srcs, tgt, pos)
                    a_chk = torch.cat([chk[keep_i]] + [chk[torch.cat([a_['pre'], a_['end']])] for a_ in al])
                    ent_isv_cur[0] = torch.cat([isv[keep_i]] + [isv[torch.cat([a_['pre'], a_['end']])] for a_ in al])
                    lg, at_ = ask(S, cache, mp, x, kv=kva, ent_chk=a_chk if args.attn else None); rec_('a', lg, at_, n_read=int(kva[FULL[0]][0].shape[2]))
                    if any(r_.startswith(('a_rec', 'b_rec')) for r_ in RD):
                        rtxt, R_ = rec_at(v, k); notes = (NOTE_HEAD + rtxt + '\n') if rtxt else ''; n_txt = ntext(notes, x) if notes else 0
                        rex = dict(n_text=n_txt, rec_cut=int(rtxt != R_['record']), rec_lines=len(rtxt.split('\n')) if rtxt else 0)
                    if 'a_rec' in RD:
                        lg, _ = ask(S, cache, mp, x, kv=kva, notes=notes); rec_('a_rec', lg, n_read=int(kva[FULL[0]][0].shape[2]) + n_txt, **rex)
                    for nm_, fn_ in (('a_rec_nh', r49_text.nohead), ('a_rec_nt', r49_text.notime_all), ('a_rec_tc', r49_text.timeclauses)):
                        if nm_ in RD:
                            t_ = fn_(rtxt) if rtxt else ''; nt_ = (NOTE_HEAD + t_ + '\n') if t_ else ''; n2 = ntext(nt_, x) if nt_ else 0
                            nvt_ = sum(len(r49_text.video_times(re.sub(r'^From \d+:\d+ to \d+:\d+:\s*', '', l_))[0]) for l_ in t_.split('\n') if l_.strip())
                            lg, _ = ask(S, cache, mp, x, kv=kva, notes=nt_)
                            rec_(nm_, lg, n_read=int(kva[FULL[0]][0].shape[2]) + n2, n_text=n2, n_vt=nvt_, rec_cut=rex['rec_cut'], rec_lines=rex['rec_lines'])
                    del kva
                    if 'b' in RD:
                        kvb = {li: (cache.layers[li].keys[:, :, keep_i], cache.layers[li].values[:, :, keep_i]) for li in FULL}
                        ent_isv_cur[0] = isv[keep_i]
                        lg, at_ = ask(S, cache, mp, x, kv=kvb, ent_chk=chk[keep_i] if args.attn else None); rec_('b', lg, at_, n_read=len(keep_i))
                        if 'b_rec' in RD:
                            lg, _ = ask(S, cache, mp, x, kv=kvb, notes=notes); rec_('b_rec', lg, n_read=len(keep_i) + n_txt, **rex)
                        del kvb
                    if 'c' in RD:
                        if len(al) >= 2:
                            rng = np.random.default_rng([seed, int(x['id'])])
                            while True:
                                pi = rng.permutation(len(al))
                                if not np.any(pi == np.arange(len(al))): break
                            kvc = moved_kv(cache, keep_i, [srcs[j] for j in pi], tgt, pos)
                            lg, _ = ask(S, cache, mp, x, kv=kvc); rec_('c', lg, n_read=int(kvc[FULL[0]][0].shape[2]),
                                                                      mean_abs_shift_s=round(float(np.mean([abs(al[j]['chk'] - al[i]['chk']) for i, j in enumerate(pi)])), 1)); del kvc
                        else: out.append(dict(base, reading='c_na'))
                    if args.checks and len(al) >= 1:
                        selfsnap = snapshot_anchors(cache, kind, chk, pos, tok, v)
                        r = read_d(S, cache, mp, x, kind, chk, pos, tok, selfsnap, base, {}); r['reading'] = 'd_self'; out.append(r)
                    if 'd' in RD:
                        if donor is not None:
                            out.append(read_d(S, cache, mp, x, kind, chk, pos, tok, donor, base, {}))
                        elif stash is not None:     # first video of the part: keep the state on CPU until the next video's anchors exist
                            stash.append(dict(x=x, mp=mp, base=base, kind=kind.cpu(), chk=chk.cpu(), pos=pos.cpu(), tok=tok.cpu(), lg_a=lg_a,
                                              kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL},
                                              lin={i: (cache.layers[i].recurrent_states.cpu(), cache.layers[i].conv_states.cpu()) for i in LIN}))
                rec_(MAIN, lg_a, at_a, n_read=len(kind))
                out.sort(key=lambda r: r['reading'] == MAIN); wall(out); nq_done += 1
        snap = snapshot_anchors(cache, kind, chk, pos, tok, v) if (args.cond == 'store' and 'd' in RD) else None
        t1 = time.time()
        if not only_d:
            w(dict(kind='video', cond=args.cond, nseg=args.nseg, M=args.M, video=v, chunks=nC, wh=list(wh), P=P, vis_tok_mean=float(np.mean(vis_tok)),
                   chunk_tok_mean=float(np.mean(chunk_tok)), nontext_per_chunk=float(np.mean(np.array(chunk_tok) - np.array(vis_tok))),
                   sec_stream=round(t1 - t0, 1), sec_per_chunk=round((t1 - t0) / nC, 4), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   final_W=W, final_n_anchor=len(anc), final_n_anchor_tok=int((kind == 5).sum()), final_n_vis_store=int((kind == 1).sum()),
                   final_total=len(kind), nq=nq_done, groups_per_chunk_mean=float(np.mean(ngroups)) if ngroups else None, seed=seed,
                   frame_fp=FP.get(v), gpu=torch.cuda.get_device_name(0)))
    return snap, cache

def process_stash(stash, cache, S, donor):
    """read d for the stashed first-video questions using a live cache object (structure only) with the stashed tensors."""
    for it in stash:
        set_kv(cache, {li: (k.to(DEV), v_.to(DEV)) for li, (k, v_) in it['kv'].items()}); set_lin(cache, {i: (r.to(DEV), c_.to(DEV)) for i, (r, c_) in it['lin'].items()})
        kind, chk, pos, tok = it['kind'].to(DEV), it['chk'].to(DEV), it['pos'].to(DEV), it['tok'].to(DEV)
        lg, _ = ask(S, cache, it['mp'], it['x'])
        chkdiff = float((lg - it['lg_a']).abs().max())
        r = read_d(S, cache, it['mp'], it['x'], kind, chk, pos, tok, donor, it['base'], dict(stash_check_maxdiff=round(chkdiff, 4)))
        w(r)
    stash.clear()

def load_snap(i):
    f = f'{DON}/{i}.pt'
    return torch.load(f, weights_only=False) if os.path.exists(f) else None

todo = [i for i, v in enumerate(vids) if not all(x['id'] in DONE for x in byv[v])]
print('cond', args.cond, 'nseg', args.nseg, 'M', args.M, 'videos', len(vids), vids, 'todo', len(todo), flush=True)
ex = ThreadPoolExecutor(1); fut = {}
def prefetch(j):
    if j < len(todo) and todo[j] not in fut: fut[todo[j]] = ex.submit(build_cpu, vids[todo[j]])
prefetch(0)
stash = []
for j, i in enumerate(todo):
    v = vids[i]; Bc, wh = fut.pop(i).result(); prefetch(j + 1)
    S = build_gpu(Bc); del Bc
    donor = load_snap(i - 1) if (args.cond == 'store' and i > 0) else None
    snap, cache = run_video(v, S, wh, donor, stash=stash if (i == 0 and args.cond == 'store') else None)
    if snap is not None and 'd' in RD:
        torch.save(snap, f'{DON}/{i}.pt.tmp'); os.replace(f'{DON}/{i}.pt.tmp', f'{DON}/{i}.pt')
    if stash and i == 1:
        process_stash(stash, cache, S, snap)
    print(j + 1, '/', len(todo), v, 'chunks', len(S['spans']), flush=True)
    del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
# videos whose d reading is missing (first video when its stash was lost, or a part with a single video): re-stream, d only
if args.cond == 'store' and 'd' in RD and len(vids) > 1:
    DONE_D = rows('d') | rows('d_na'); DONE = rows(MAIN)
    for i, v in enumerate(vids):
        miss = [x for x in byv[v] if x['id'] in DONE and x['id'] not in DONE_D]
        if not miss: continue
        dn = load_snap(i - 1) if i > 0 else load_snap(1)
        if dn is None: print('no donor for', v, flush=True); continue
        Bc, wh = build_cpu(v); S = build_gpu(Bc); del Bc
        print('re-stream for d:', v, len(miss), flush=True)
        _, cache = run_video(v, S, wh, dn, only_d=True); del cache, S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
