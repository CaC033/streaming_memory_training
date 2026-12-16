"""gemma1.py - first try of the Later-Use Memory retention rule on Gemma 4 E4B (2026-12-08; user: "我想试试gemma 4用我们这个later use memory行不行",
"能不能先用lvbench的那个subset试试看"). No training. LVBench = ovo-51's 20 videos / 314 questions (data/qsel51.json; --vset all = all 103 videos / 1,549 questions), question at the video end.
2026-12-14 (user: "gemma是不是只跑过lvbench，补一下videomme吧"): --bench videomme runs the same streams on Video-MME (all 900 videos / 2,700 MC,
no subtitles, data/videomme/vmme_stream.jsonl, question at the video end); rows then also carry track (short/medium/long) and domain.

Gemma 4 E4B: 42 layers; full-attention layers 5/11/17/23/29/35/41, the rest are sliding-window (512) layers; layers 24-41 reuse the keys/values of
layers 22 (sliding) and 23 (full), so only layers 5/11/17/23 own long-range KV. Video is fed as a stream, 1 frame per second, one frame per step
(timestamp + <|image> + 66 soft tokens + <image|>, about 75 tokens), true stream positions.

Streams (each is its own pass over the video; question reads do not change the cache; 4 cyclic option orders):
  Q         question only
  native32  32 evenly spaced frames, nothing evicted (what the Gemma processor does by default)
  full      every frame, nothing evicted in the 4 owning full-attention layers
  ours      bounded: per owning layer and KV head keep prefix + store + recent window (WN = 1024 tokens), M entries in total; a token collects the
            attention it gets from later frames (all query heads of every layer that reads its KV) while it is in the recent window, the score
            freezes when it leaves, the store keeps the top entries by that score (port of m100lib.stream100; budget uniform over the 4 layers)
  rand      same budget, a random score at the moment a token leaves the window
  recent    same budget, the newest tokens
Checks on the first video of each part, first 32 frames: (A) my streamed full pass + read agrees with the plain Hugging Face forward on the
processor-built prompt (same token ids; letter logits close); (B) ours with an unlimited budget equals full exactly.
"""
import os, sys, json, time, argparse, numpy as np, torch
from decord import VideoReader, cpu as dcpu
from transformers import AutoProcessor, AutoModelForMultimodalLM
from transformers.video_utils import VideoMetadata

ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/rg1/lvb20'); ap.add_argument('--videos', default=''); ap.add_argument('--maxsec', type=int, default=0)
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--vset', default='sub20', choices=['sub20', 'all']); ap.add_argument('--streams', default='native32,full,ours,rand,recent')
ap.add_argument('--bench', default='lvbench', choices=['lvbench', 'videomme'])
args = ap.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); MP = '/data/gpfs/projects/punim2888/models/gemma-4-E4B-it'; DEV = 'cuda'; WN = 1024; NCHK = 32
torch.set_grad_enabled(False); OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
pr = AutoProcessor.from_pretrained(MP); tok = pr.tokenizer
model = AutoModelForMultimodalLM.from_pretrained(MP, dtype=torch.bfloat16, attn_implementation='eager').to(DEV).eval()
base = model.model; LM = base.language_model; EMB = LM.embed_tokens; TC = model.config.text_config; LT = list(TC.layer_types); NLAY = len(LT)
FS = NLAY - TC.num_kv_shared_layers; OWN_G = [i for i in range(FS) if LT[i] == 'full_attention']; OWN_S = [i for i in range(FS) if LT[i] != 'full_attention']
READERS = {li: [li] for li in OWN_G}; READERS[OWN_G[-1]] += [i for i in range(FS, NLAY) if LT[i] == 'full_attention']
SW = TC.sliding_window; NH = TC.num_attention_heads; PAD = TC.pad_token_id; VID = model.config.video_token_id; BOI = model.config.boi_token_id
EOI = model.config.eoi_token_id; CAPV = TC.final_logit_softcapping; MINV = torch.finfo(torch.bfloat16).min
LET = [tok.encode(c, add_special_tokens=False)[0] for c in 'ABCDE']; PRE = tok.encode('<bos><|turn>user\n', add_special_tokens=False)
print('layers', NLAY, 'own_g', OWN_G, 'readers', READERS, 'n own_s', len(OWN_S), 'SW', SW, 'NH', NH, 'PAD', PAD, 'LET', LET, 'PRE', PRE, flush=True)
CAP = {'on': False, 'W': {}}
def _hook(mod, inp, out):
    if CAP['on']: CAP['W'][mod.layer_idx] = out[1]
for li in sorted(set(sum(READERS.values(), []))): LM.layers[li].self_attn.register_forward_hook(_hook)

class GC:
    """KV buffers for the layers that own keys/values. update() appends (or, when frozen, only returns the concatenation)."""
    def __init__(s, reserve): s.bk = {}; s.bv = {}; s.n = {}; s.frozen = False; s.reserve = reserve
    def update(s, k, v, li, *a, **kw):
        Q = k.shape[2]; n = s.n.get(li, 0)
        if li not in s.bk or s.bk[li].shape[2] < n + Q:
            cap = max(n + Q + 256, (s.reserve if li in OWN_G else SW + 1024))
            nk = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3]); nv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
            if n: nk[:, :, :n] = s.bk[li][:, :, :n]; nv[:, :, :n] = s.bv[li][:, :, :n]
            s.bk[li] = nk; s.bv[li] = nv
        s.bk[li][:, :, n:n + Q] = k; s.bv[li][:, :, n:n + Q] = v
        if not s.frozen: s.n[li] = n + Q
        return s.bk[li][:, :, :n + Q], s.bv[li][:, :, :n + Q]
    def get_seq_length(s, *a, **kw): return 0
    @property
    def ns(s): return s.n.get(OWN_S[0], 0)
    @property
    def ng(s): return s.n.get(OWN_G[0], 0)
    def prune_sliding(s):
        for li in OWN_S:
            n = s.n[li]
            if n > SW:
                s.bk[li][:, :, :SW] = s.bk[li][:, :, n - SW:n].clone(); s.bv[li][:, :, :SW] = s.bv[li][:, :, n - SW:n].clone(); s.n[li] = SW
    def gather(s, li, cols):
        n = s.n[li]; n2 = cols.shape[1]; ix = cols[None, :, :, None]
        K = torch.gather(s.bk[li][:, :, :n], 2, ix.expand(-1, -1, -1, s.bk[li].shape[-1])); V = torch.gather(s.bv[li][:, :, :n], 2, ix.expand(-1, -1, -1, s.bv[li].shape[-1]))
        s.bk[li][:, :, :n2] = K; s.bv[li][:, :, :n2] = V; s.n[li] = n2

def fwd(ids, feats, a, C):
    ids = torch.tensor(ids, device=DEV)[None]; Q = ids.shape[1]; mm = ids == VID; llm = ids.masked_fill(mm, PAD); e = EMB(llm)
    pli = LM.get_per_layer_inputs(llm, e)
    if feats is not None: e = e.masked_scatter(mm[..., None].expand_as(e), feats.to(e.dtype))
    pos = torch.arange(a, a + Q, device=DEV); Ts, Tg = C.ns, C.ng
    kp = torch.arange(a - Ts, a + Q, device=DEV); ok = (kp[None] <= pos[:, None]) & (pos[:, None] - kp[None] < SW)
    ms = torch.zeros(Q, Ts + Q, device=DEV, dtype=e.dtype).masked_fill(~ok, MINV)
    mg = torch.zeros(Q, Tg + Q, device=DEV, dtype=e.dtype); mg[:, Tg:] = torch.triu(torch.full((Q, Q), MINV, device=DEV, dtype=e.dtype), 1)
    out = LM(inputs_embeds=e, per_layer_inputs=pli, attention_mask={'full_attention': mg[None, None], 'sliding_attention': ms[None, None]},
             position_ids=pos[None], past_key_values=C, use_cache=True)
    return out.last_hidden_state

def frame_ids(t, first, nper):
    s = f'{t // 60:02d}:{t % 60:02d} '
    return tok.encode(s if first else ' ' + s, add_special_tokens=False) + [BOI] + [VID] * nper + [EOI]

def qtext(q, k):
    n = len(q['options']); o = [q['options'][(p + k) % n] for p in range(n)]
    return '\n' + q['question'] + '\n' + '\n'.join(f'{"ABCDE"[p]}. {o[p]}' for p in range(n)) + "\nAnswer with the option's letter from the given choices directly."
SUF = '<turn|>\n<|turn>model\n'

def stream(F, FID, rule, M):
    nF = len(FID); tot = sum(map(len, FID)) + len(PRE); C = GC(tot + 512 if rule == 'full' else min(tot, M) + 2048)
    fwd(PRE, None, 0, C); P = len(PRE); a = P; E = lambda *sh, dt=torch.float32: torch.zeros(*sh, dtype=dt, device=DEV)
    NKV = C.bk[OWN_G[0]].shape[1]; otok = [E(NKV, 0, dt=torch.long) for _ in OWN_G]; oscr = [E(NKV, 0) for _ in OWN_G]; ruse = [E(NKV, 0) for _ in OWN_G]
    rtok = E(0, dt=torch.long); rchk = E(0, dt=torch.long); nev = 0; g = torch.Generator(device=DEV); g.manual_seed(0)
    for k in range(nF):
        L = len(FID[k]); CAP['on'] = rule == 'ours'; CAP['W'] = {}
        fwd(FID[k], F[k], a, C); CAP['on'] = False; C.prune_sliding()
        if rule != 'full':
            nprev = len(rtok); rtok = torch.cat([rtok, torch.arange(a, a + L, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            for j, li in enumerate(OWN_G):
                ruse[j] = torch.cat([ruse[j], E(NKV, L)], 1)
                if rule == 'ours' and nprev:
                    o = P + otok[j].shape[1]
                    for r in READERS[li]:
                        ruse[j][:, :nprev] += CAP['W'][r][0][:, :, o:o + nprev].float().reshape(NKV, NH // NKV, L, nprev).sum((1, 2))
            CAP['W'] = {}; nf = 0
            while True:
                rc = rchk[nf:]
                if len(rc) <= WN or int(rc[0]) == int(rc[-1]): break
                nf += int((rc == rc[0]).sum())
            if nf:
                lv = rtok[:nf]; nrec = len(rtok) - nf; cap = max(0, M - P - nrec)
                for j, li in enumerate(OWN_G):
                    assert C.n[li] == P + otok[j].shape[1] + len(rtok)
                    sc = ruse[j][:, :nf] if rule == 'ours' else torch.rand(NKV, nf, device=DEV, generator=g) if rule == 'rand' else lv[None].expand(NKV, -1).float()
                    ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); cscr = torch.cat([oscr[j], sc], 1); nc = ctok.shape[1]
                    if nc > cap:
                        ki = cscr.topk(cap, dim=1).indices; ki = ki.gather(1, ctok.gather(1, ki).argsort(1)); nev += 1
                        ar = lambda x0, m: (x0 + torch.arange(m, device=DEV))[None].expand(NKV, -1)
                        C.gather(li, torch.cat([ar(0, P), P + ki, ar(P + nc, nrec)], 1)); otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki)
                    else: otok[j] = ctok; oscr[j] = cscr
                    ruse[j] = ruse[j][:, nf:]
                rtok = rtok[nf:]; rchk = rchk[nf:]
        a += L
    return C, a, dict(n_evict=nev, kv_len=[C.n[li] for li in OWN_G], store=[int(o.shape[1]) for o in otok], positions=a)

def read(C, a, q, orders=None):
    n = len(q['options']); out = {}; C.frozen = True
    for k in (orders if orders is not None else range(min(n, 4))):
        h = fwd(tok.encode(qtext(q, k) + SUF, add_special_tokens=False), None, a, C)[0, -1]
        lg = model.lm_head(h).float(); lg = torch.tanh(lg / CAPV) * CAPV if CAPV else lg; out[k] = [round(float(x), 4) for x in lg[LET[:n]]]
    C.frozen = False; return out

def load(path, nF):
    vr0 = VideoReader(path, ctx=dcpu(0)); h, w = vr0[0].shape[:2]; s = 360 / min(h, w); W_, H_ = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    fps = vr0.get_avg_fps(); n = len(vr0); del vr0; vr = VideoReader(path, ctx=dcpu(0), width=W_, height=H_); nF = min(nF, int(n / fps))
    idx = [min(n - 1, int(round(t * fps))) for t in range(nF)]; feats = []; first = None
    for i in range(0, nF, 32):
        fr = vr.get_batch(idx[i:i + 32]).asnumpy()
        md = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=idx[i:i + 32], duration=n / fps, video_backend='decord')
        o = pr(text=['<|video|>'], videos=[list(fr)], video_metadata=[md], do_sample_frames=False, return_tensors='pt')
        f = base.get_video_features(o['pixel_values_videos'].to(DEV, torch.bfloat16), o['video_position_ids'].to(DEV), return_dict=True).pooler_output
        feats.append(f.reshape(len(fr), -1, f.shape[-1]))
        if first is None: first = (fr, idx[:32], n, fps)
    return torch.cat(feats), first

def checks(F, FID, q, first, nper):
    fr, idx, n, fps = first; m = min(NCHK, len(FID)); res = {}
    C, a, _ = stream(F[:m], FID[:m], 'full', 0); mine = read(C, a, q, [0])[0]; del C
    text = '<bos><|turn>user\n<|video|>' + qtext(q, 0) + SUF
    md = VideoMetadata(total_num_frames=n, fps=1.0, frames_indices=list(range(m)), duration=float(n), video_backend='decord')
    o = pr(text=[text], videos=[list(fr[:m])], video_metadata=[md], do_sample_frames=False, return_tensors='pt')
    my_ids = PRE + sum(FID[:m], []) + tok.encode(qtext(q, 0) + SUF, add_special_tokens=False); hf_ids = o['input_ids'][0].tolist()
    res['ids_equal'] = my_ids == hf_ids
    if not res['ids_equal']:
        d = next((i for i, (x, y) in enumerate(zip(my_ids, hf_ids)) if x != y), -1); print('ID MISMATCH at', d, len(my_ids), len(hf_ids), my_ids[max(0, d - 8):d + 8], hf_ids[max(0, d - 8):d + 8], flush=True)
    out = model(input_ids=o['input_ids'].to(DEV), attention_mask=o['attention_mask'].to(DEV), pixel_values_videos=o['pixel_values_videos'].to(DEV, torch.bfloat16),
                video_position_ids=o['video_position_ids'].to(DEV))
    hf = [round(float(x), 4) for x in out.logits[0, -1].float()[LET[:len(q['options'])]]]
    res['mine'] = mine; res['hf'] = hf; res['max_abs_diff'] = round(max(abs(x - y) for x, y in zip(mine, hf)), 4)
    # 2026-12-09: the argmax condition is dropped from the pass rule. Part 0 of the full LVBench run stopped on a question whose top two letters are
    # 0.125 apart in the Hugging Face forward (26.25 vs 26.125) while the logits agree within 0.27, like every other part; the argmax is still recorded.
    hs = sorted(hf); res['argmax_equal'] = int(np.argmax(mine)) == int(np.argmax(hf)); res['hf_top2_gap'] = round(hs[-1] - hs[-2], 4)
    # 2026-12-16 (user chose this): limit 0.5 -> 1.5. On Video-MME, 3 of 37 part checks went over 0.5 (1.10, 0.65, 0.85; the others at most 0.47),
    # each with the same token ids, the same argmax and ours-unlimited == full exactly, i.e. bf16 differences between feeding 32 frames one
    # step at a time and the one-shot Hugging Face forward, not a wrong token or wrong position. ids_equal and B_unlimited_eq_full stay exact.
    res['A_stream_matches_hf'] = bool(res['ids_equal'] and res['max_abs_diff'] < 1.5)
    top = torch.topk(out.logits[0, -1].float(), 5).indices.tolist(); res['hf_top5'] = [tok.decode([t]) for t in top]
    C, a, _ = stream(F[:m], FID[:m], 'ours', 10 ** 9); res['B_unlimited_eq_full'] = read(C, a, q, [0])[0] == mine; del C
    C, a, st = stream(F[:m], FID[:m], 'ours', 2048); res['small_budget'] = dict(st, letters=read(C, a, q, [0])[0]); del C
    res['pass'] = bool(res['A_stream_matches_hf'] and res['B_unlimited_eq_full']); return res

QALL = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl' if args.bench == 'lvbench' else f'{B}/data/videomme/vmme_stream.jsonl')]
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos'] if args.bench == 'lvbench' and args.vset == 'sub20' else sorted({q['video_rel'] for q in QALL})
if args.videos: mine_v = args.videos.split(',')
else: mine_v = VALL[args.part::args.nparts]
SEL = [x for x in args.streams.split(',') if x]; assert set(SEL) <= {'native32', 'full', 'ours', 'rand', 'recent'}, SEL
print('bench', args.bench, 'videos', len(mine_v), 'questions', sum(q['video_rel'] in mine_v for q in QALL), 'gpu', torch.cuda.get_device_name(0), 'M', args.M, 'streams', SEL, flush=True)
FIRST = [True]
def one(v):
    qs = [q for q in QALL if q['video_rel'] == v]; t0 = time.time(); torch.cuda.reset_peak_memory_stats(); sec = {}; SM = {}
    nF = int(max(q['realtime'] for q in qs)); nF = min(nF, args.maxsec) if args.maxsec else nF
    F, first = load(qs[0]['video'], nF); nF = F.shape[0]; nper = F.shape[1]; FID = [frame_ids(t, t == 0, nper) for t in range(nF)]; sec['prep'] = round(time.time() - t0, 1)
    if FIRST[0]:
        SM = checks(F, FID, qs[0], first, nper); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        if not SM['pass']: print('CHECK FAILED, stopping'); sys.exit(1)
    LG = {q['id']: {} for q in qs}; ST = {}
    C = GC(64); fwd(PRE, None, 0, C)
    for q in qs:
        for k, x in read(C, len(PRE), q).items(): LG[q['id']][f'Q@o{k}'] = x
    del C
    for name in SEL:
        t1 = time.time()
        if name == 'native32':
            ix = sorted(set(np.linspace(0, nF - 1, 32).round().astype(int).tolist())); fid = [frame_ids(t, i == 0, nper) for i, t in enumerate(ix)]
            C, a, st = stream(F[ix], fid, 'full', 0)
        else: C, a, st = stream(F, FID, name, args.M)
        sec['stream_' + name] = round(time.time() - t1, 1); ST[name] = st
        for q in qs:
            for k, x in read(C, a, q).items(): LG[q['id']][f'{name}@o{k}'] = x
        del C; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=q['id'], video=v, task=q['task'], track=q.get('track'), domain=q.get('domain'), n=len(q['options']), gt=q['gt'], realtime=q['realtime'], lg=LG[q['id']]) for q in qs]
    right = {nm: sum(int(np.argmax(LG[q['id']][f'{nm}@o0'])) == q['gt'] for q in qs) for nm in ['Q'] + SEL}
    summ = dict(kind='v', video=v, nF=nF, nper=nper, tok_per_frame=len(FID[1]) if nF > 1 else len(FID[0]), sec=sec, stats=ST, checks=SM, M=args.M, WN=WN,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), job=os.environ.get('SLURM_JOB_ID'), total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r in rows + [summ]: fo.write(json.dumps(r) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'frames', nF, 'q', len(qs), 'sec', sec, 'total', summ['total'], 'gb', summ['gb_peak'], 'kv', {k: s['kv_len'][0] for k, s in ST.items()}, 'right_o0', right, flush=True)
    del F
import gc
for v in mine_v:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    gc.collect(); torch.cuda.empty_cache()
    if os.path.exists(f'{OD}/{v}.oom') and torch.cuda.get_device_properties(0).total_memory < 70e9:
        print(v, 'skipped: .oom marker and a GPU under 70 GB', flush=True); continue
    try: one(v)
    except torch.OutOfMemoryError as e:
        with open(f'{OD}/{v}.oom', 'a') as fo: fo.write(json.dumps(dict(gpu=torch.cuda.get_device_name(0), job=os.environ.get('SLURM_JOB_ID'), err=str(e)[:200])) + '\n')
        print('OOM', v, torch.cuda.get_device_name(0), flush=True)
print('ALL_DONE_GEMMA1', flush=True)
