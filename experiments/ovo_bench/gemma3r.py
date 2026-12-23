"""gemma3r.py (gemma-3): the PR #14 two-pass read (bayes_kl_gated) on Gemma 4 E4B, on the Later-Use store and on a Random store in the same job.
Built by mk_gemma3r.py = gemma2b.py + gemma3r_new.py; streams, stores and plain reads are gemma2b.py unchanged. How to run: tasks/GPU_HANDOFF_2026-12-23.md, Job E.
Reads per store (keys <store>@o<k> = plain, <store>.<arm>@o<k>): raw = bias from the question's own mid-depth attention; raw_nogate = the same without the KL gate;
sub = after projecting out the template-token part; sub_ts = sub + timestamp rule (PR #14 as shipped); other = sub bias of another question of the same video (control).
Extra env: GEMMA_MODEL (model folder), SMT_VIDEO_DIR (folder with the videos). The text below is gemma2b.py's own description.

gemma2b.py - gemma-2 full LVBench run with two layout streams (2026-12-17; user: "布局也加上吧"). Code = gemma2.py with only:
  streams  first2 = Later-Use score as 'ours', but the store sits only in the first half of the owning layers (5, 11) at twice the budget; the other
                    owning layers (17, 23) keep prefix + recent window only. This is the Qwen layout rule of the paper applied as is
                    (m150 base: first half of the full-attention layers at 2x).
           mid2   = the same with the store in layers 11 and 17 at twice the budget (the two layers the pilot's hide reads point to; chosen
                    on the pilot's LVBench questions, so an analysis row, not a setting for the main table).
           Total stored entries are the same as 'ours' in both.
  Owning layers now can have caches of different lengths, so the full-attention mask is rebuilt per reader layer (pre-hook) when its owner's
  cache length differs from the first owning layer's; with equal lengths (every gemma2.py stream) the hook leaves the mask untouched.
  Check added: on a small-budget layout stream, per reader layer the attention has the owner's cache length, is exactly 0 from a question token
  to later question tokens and > 0 on the cached columns, the store is empty exactly in the layers with factor 0, and the factor-2 layers evict.
gemma2.py's docstring follows."""
"""gemma2.py - gemma-2 (2026-12-16; user: "要让我们的论文更完整，可能继续gemma会好一点", "跑吧"): which parts of the Later-Use Memory design carry over to
Gemma 4 E4B. No training. Pilot on LVBench ovo-51's 20 videos / 314 questions (--vset all = full set). Code = gemma1.py with only:
  streams  ours   = gemma1 'ours' unchanged (frozen later-use score, top-k per owning layer and KV head)
           age    = score keeps accumulating while the entry stays in the cache (recent window and store); rank = accumulated / age in frames since
                    the token's frame arrived (port of m155 Aage; Qwen3.5-2B -12.4, 9B -9.0)
           shared = frozen score summed over the 4 owning layers and their KV heads; one selection for all 8 units (port of m157 Sall; 2B +0.2)
  reads on the 'ours' cache (question reads only, the cache is not changed; 4 cyclic option orders each):
           ours.h5 / h11 / h17 / h23 = the stored entries (not prefix, not recent window) of that owning layer are hidden (-inf) from the question
                    in every layer that reads its keys/values (layer 23's are read by 23/29/35/41); ours.h23self = hidden in layer 23 only;
                    ours.hlate = hidden in 29/35/41 only; ours.hall = all stores hidden (Gemma analogue of m155 A1mF / A1mB, ovo-67)
           ours.other = another video's stored entries in the same slots (content control); donor = the video processed just before in this
                    job (the first video waits for the second one's store)
Claim tested: (1) the stored entries carry this video's content (other < own); (2) fixing the score after the recent window beats an
accumulating score on Gemma too; (3) which owning layers the question reads the store from. Outcomes: other ~ own -> the store is not what
answers, stop and ask; age >= ours -> the short-window claim is Qwen-specific, report; hide reads decide which layout stream to run next.
Checks added on the first video (32 frames, small budget): hide with an empty range = plain read; own store swapped in = plain read; all stores
hidden changes the letters and matches the read after the store entries are physically removed (within bf16 steps); age / shared with an
unlimited budget = full. After the code review (2026-12-17): the hide reads are checked exactly (attention from the question to the store columns is
0 in the hidden reader layers, > 0 in the others); the swap is checked on the tensors with a donor that differs from the own store; letter-level
comparisons are recorded only (bf16 letter scores move in steps of 0.125). gemma1.py's docstring follows."""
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
import os, sys, json, time, argparse, math, re, numpy as np, torch
from decord import VideoReader, cpu as dcpu
from transformers import AutoProcessor, AutoModelForMultimodalLM
from transformers.video_utils import VideoMetadata

ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/rg3/lvb20'); ap.add_argument('--videos', default=''); ap.add_argument('--maxsec', type=int, default=0)
ap.add_argument('--M', type=int, default=8192); ap.add_argument('--vset', default='sub20', choices=['sub20', 'all']); ap.add_argument('--streams', default='ours,rand')
ap.add_argument('--extra', type=int, default=0)   # 1 = also gemma2b's hide-one-layer and other-video reads on ours
ap.add_argument('--bench', default='lvbench', choices=['lvbench', 'videomme'])
args = ap.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); MP = os.environ.get('GEMMA_MODEL', '/data/gpfs/projects/punim2888/models/gemma-4-E4B-it'); DEV = 'cuda'; WN = 1024; NCHK = 32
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
BIAS = {}   # reader layer -> (first store column, (KV heads, S) values added to the attention logits); set only inside read()
HIDE = {}   # reader layer -> (lo, hi): key columns hidden from every query of the forward; set only inside read()
TGS = {}    # owning layer -> its cache length just before the current fwd() call; empty outside fwd()
OWNER = {r: o for o, rs in READERS.items() for r in rs}
def _pre(mod, a_, kw):
    li = mod.layer_idx; m = kw['attention_mask']; new = False; tg = TGS.get(OWNER[li])
    if tg is not None and m.shape[-1] != tg + m.shape[-2]:   # layout streams: this layer's cache is not as long as the first owning layer's
        Qn = m.shape[-2]; m = torch.cat([m.new_zeros(*m.shape[:-1], tg), m[..., -Qn:]], -1); new = True
    r = HIDE.get(li)
    if r is not None and r[1] > r[0]:
        m = m if new else m.clone(); m[..., r[0]:r[1]] = MINV; new = True
    b = BIAS.get(li)
    if b is not None:   # per KV head: every query head of that KV head gets the same bias on the store columns
        m = m.float().expand(-1, NH, -1, -1).clone(); m[..., b[0]:b[0] + b[1].shape[1]] += b[1].repeat_interleave(NH // b[1].shape[0], 0)[None, :, None, :]; new = True
    if not new: return None
    kw['attention_mask'] = m; return a_, kw
for li in sorted(set(sum(READERS.values(), []))): LM.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
P0 = len(PRE); LASTG = OWN_G[-1]; SCORED = ('ours', 'age', 'shared', 'first2', 'mid2')
assert len(OWN_G) == 4
LAYOUT = {'first2': [2, 2, 0, 0], 'mid2': [0, 2, 2, 0]}   # budget factor per owning layer; 0 = prefix + recent window only
HSETS = {f'h{li}': [li] for li in OWN_G[:-1]}
HSETS.update({f'h{LASTG}': list(READERS[LASTG]), f'h{LASTG}self': [LASTG], 'hlate': list(READERS[LASTG][1:]), 'hall': sorted(set(sum(READERS.values(), [])))})
print('P0', P0, 'hide sets', HSETS, flush=True)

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
    TGS.clear(); TGS.update({o: C.n.get(o, 0) for o in OWN_G})
    try:
        out = LM(inputs_embeds=e, per_layer_inputs=pli, attention_mask={'full_attention': mg[None, None], 'sliding_attention': ms[None, None]},
                 position_ids=pos[None], past_key_values=C, use_cache=True)
    finally: TGS.clear()
    return out.last_hidden_state

def frame_ids(t, first, nper):
    s = f'{t // 60:02d}:{t % 60:02d} '
    return tok.encode(s if first else ' ' + s, add_special_tokens=False) + [BOI] + [VID] * nper + [EOI]

def qtext(q, k):
    n = len(q['options']); o = [q['options'][(p + k) % n] for p in range(n)]
    return '\n' + q['question'] + '\n' + '\n'.join(f'{"ABCDE"[p]}. {o[p]}' for p in range(n)) + "\nAnswer with the option's letter from the given choices directly."
SUF = '<turn|>\n<|turn>model\n'

def stream(F, FID, rule, M):
    nF = len(FID); tot = sum(map(len, FID)) + len(PRE); FAC = LAYOUT.get(rule, [1] * len(OWN_G)); C = GC(tot + 512 if rule == 'full' else min(tot, max(FAC) * M) + 2048)
    fwd(PRE, None, 0, C); P = len(PRE); a = P; E = lambda *sh, dt=torch.float32: torch.zeros(*sh, dtype=dt, device=DEV)
    NKV = C.bk[OWN_G[0]].shape[1]; otok = [E(NKV, 0, dt=torch.long) for _ in OWN_G]; oscr = [E(NKV, 0) for _ in OWN_G]; ruse = [E(NKV, 0) for _ in OWN_G]
    rtok = E(0, dt=torch.long); rchk = E(0, dt=torch.long); nev = 0; ochk = [E(NKV, 0, dt=torch.long) for _ in OWN_G]; g = torch.Generator(device=DEV); g.manual_seed(0)
    for k in range(nF):
        L = len(FID[k]); CAP['on'] = rule in SCORED; CAP['W'] = {}
        fwd(FID[k], F[k], a, C); CAP['on'] = False; C.prune_sliding()
        if rule != 'full':
            nprev = len(rtok); rtok = torch.cat([rtok, torch.arange(a, a + L, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
            for j, li in enumerate(OWN_G):
                ruse[j] = torch.cat([ruse[j], E(NKV, L)], 1)
                if rule in SCORED and nprev:
                    o = P + otok[j].shape[1]
                    for r in READERS[li]:
                        ruse[j][:, :nprev] += CAP['W'][r][0][:, :, o:o + nprev].float().reshape(NKV, NH // NKV, L, nprev).sum((1, 2))
                no = otok[j].shape[1]
                if rule == 'age' and no:   # unfrozen: stored entries keep collecting attention from later frames (as m155 Aage)
                    for r in READERS[li]: oscr[j] += CAP['W'][r][0][:, :, P:P + no].float().reshape(NKV, NH // NKV, L, no).sum((1, 2))
            CAP['W'] = {}; nf = 0
            while True:
                rc = rchk[nf:]
                if len(rc) <= WN or int(rc[0]) == int(rc[-1]): break
                nf += int((rc == rc[0]).sum())
            if nf:
                lv = rtok[:nf]; lvc = rchk[:nf]; nrec = len(rtok) - nf; cap = max(0, M - P - nrec)
                if rule == 'shared':   # one ranking for all store units: frozen score summed over owning layers and KV heads (as m157 Sall)
                    for j in range(1, len(OWN_G)): assert otok[j].shape == otok[0].shape and bool((otok[j] == otok[0]).all())
                    SALL = sum(torch.cat([oscr[j], ruse[j][:, :nf]], 1).sum(0) for j in range(len(OWN_G)))
                for j, li in enumerate(OWN_G):
                    assert C.n[li] == P + otok[j].shape[1] + len(rtok)
                    sc = ruse[j][:, :nf] if rule in SCORED else torch.rand(NKV, nf, device=DEV, generator=g) if rule == 'rand' else lv[None].expand(NKV, -1).float()
                    ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); cscr = torch.cat([oscr[j], sc], 1); nc = ctok.shape[1]; cchk = torch.cat([ochk[j], lvc[None].expand(NKV, -1)], 1)
                    capj = FAC[j] * cap
                    if nc > capj:
                        rank = cscr / (k - cchk + 1).clamp(min=1).float() if rule == 'age' else SALL[None].expand(NKV, -1) if rule == 'shared' else cscr
                        ki = rank.topk(capj, dim=1).indices if capj > 0 else ctok.new_zeros(NKV, 0); ki = ki.gather(1, ctok.gather(1, ki).argsort(1)); nev += 1
                        ar = lambda x0, m: (x0 + torch.arange(m, device=DEV))[None].expand(NKV, -1)
                        C.gather(li, torch.cat([ar(0, P), P + ki, ar(P + nc, nrec)], 1)); otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ochk[j] = cchk.gather(1, ki)
                    else: otok[j] = ctok; oscr[j] = cscr; ochk[j] = cchk
                    ruse[j] = ruse[j][:, nf:]
                rtok = rtok[nf:]; rchk = rchk[nf:]
        a += L
    if rule == 'shared': assert all(bool((o == otok[0][:1]).all()) for o in otok)   # one selection for all layers and KV heads
    C.ochk = ochk; C.otok = otok   # second (= frame index) and stream position of every stored entry, per owning layer (KV heads, S)
    return C, a, dict(n_evict=nev, kv_len=[C.n[li] for li in OWN_G], store=[int(o.shape[1]) for o in otok], positions=a,
                      age_med=[round(float((nF - 1 - o[0].float()).median()), 1) if o.shape[1] else None for o in ochk])

def read(C, a, q, orders=None, hide=None, bias=None):
    # hide = (reader layers, (lo, hi)): those layers' queries cannot attend to key columns lo:hi during this read
    n = len(q['options']); out = {}; C.frozen = True; HIDE.clear(); BIAS.clear()
    if bias: BIAS.update(bias)
    if hide is not None: HIDE.update({r: hide[1] for r in hide[0]})
    try:
        for k in (orders if orders is not None else range(min(n, 4))):
            h = fwd(tok.encode(qtext(q, k) + SUF, add_special_tokens=False), None, a, C)[0, -1]
            lg = model.lm_head(h).float(); lg = torch.tanh(lg / CAPV) * CAPV if CAPV else lg; out[k] = [round(float(x), 4) for x in lg[LET[:n]]]
    finally: C.frozen = False; HIDE.clear(); BIAS.clear()
    return out

def snap(C, S): return {li: (C.bk[li][:, :, P0:P0 + S].clone(), C.bv[li][:, :, P0:P0 + S].clone()) for li in OWN_G}
def swap_read(C, a, qs, S, don, orders=None, chk=None):
    """Read with another video's stored entries written into this cache's store slots (the 4 owning layers, per KV head); the own prefix, recent
    window and sliding-window layers stay. A donor store of another length is resampled evenly in time. The own store is put back afterwards."""
    own = snap(C, S); Sd = don[OWN_G[0]][0].shape[2]; ix = torch.linspace(0, Sd - 1, S, device=DEV).round().long()
    try:
        for li in OWN_G: C.bk[li][:, :, P0:P0 + S] = don[li][0][:, :, ix]; C.bv[li][:, :, P0:P0 + S] = don[li][1][:, :, ix]
        if chk is not None:
            chk['store_is_donor'] = all(torch.equal(C.bk[li][:, :, P0:P0 + S], don[li][0][:, :, ix]) and torch.equal(C.bv[li][:, :, P0:P0 + S], don[li][1][:, :, ix]) for li in OWN_G)
            chk['outside_same'] = all(torch.equal(C.bk[li][:, :, :P0], chk['full0'][li][0][:, :, :P0]) and torch.equal(C.bk[li][:, :, P0 + S:C.n[li]], chk['full0'][li][0][:, :, P0 + S:])
                                      and torch.equal(C.bv[li][:, :, :P0], chk['full0'][li][1][:, :, :P0]) and torch.equal(C.bv[li][:, :, P0 + S:C.n[li]], chk['full0'][li][1][:, :, P0 + S:]) for li in OWN_G)
        out = {q['id']: read(C, a, q, orders) for q in qs}
    finally:
        for li in OWN_G: C.bk[li][:, :, P0:P0 + S] = own[li][0]; C.bv[li][:, :, P0:P0 + S] = own[li][1]
    return out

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
    C, a, st = stream(F[:m], FID[:m], 'ours', 2048); base = read(C, a, q, [0])[0]; res['small_budget'] = dict(st, letters=base); S = st['store'][0]; rg = (P0, P0 + S)
    assert S > 0 and all(C.n[li] == C.n[OWN_G[0]] for li in OWN_G)
    res['C_hide_empty_eq'] = read(C, a, q, [0], hide=(HSETS['hall'], (P0, P0)))[0] == base
    full0 = {li: (C.bk[li][:, :, :C.n[li]].clone(), C.bv[li][:, :, :C.n[li]].clone()) for li in OWN_G}
    same = lambda: all(torch.equal(C.bk[li][:, :, :C.n[li]], full0[li][0]) and torch.equal(C.bv[li][:, :, :C.n[li]], full0[li][1]) for li in OWN_G)
    res['D_self_donor_eq'] = swap_read(C, a, [q], S, snap(C, S), [0])[q['id']][0] == base
    # a donor that differs from the own store and has another length: the own store reversed in time, first half
    don2 = {li: (k_.flip(2)[:, :, :S // 2].clone(), v_.flip(2)[:, :, :S // 2].clone()) for li, (k_, v_) in snap(C, S).items()}; ck = dict(full0=full0)
    oth = swap_read(C, a, [q], S, don2, [0], chk=ck)[q['id']][0]; res['D_other_letters'] = oth; res['D_other_changes'] = oth != base
    res['D_swap_store_is_donor'] = ck['store_is_donor']; res['D_swap_outside_same'] = ck['outside_same']; res['D_restored_exact'] = same()
    # exact test of the hide reads: attention from the question to the store columns is 0 in the hidden reader layers and > 0 in the others
    def att_store(hide):
        CAP['on'] = True; CAP['W'] = {}
        try: read(C, a, q, [0], hide=hide)
        finally: CAP['on'] = False
        r = {li: float(CAP['W'][li][0][:, :, P0:P0 + S].float().max()) for li in HSETS['hall']}; CAP['W'] = {}; return r
    a0 = att_store(None); res['E_att_plain'] = {str(k_): round(v_, 6) for k_, v_ in a0.items()}; okE = all(v_ > 0 for v_ in a0.values()); res['E_att_hidden'] = {}
    for hn, hl in HSETS.items():
        ah = att_store((hl, rg)); res['E_att_hidden'][hn] = {str(k_): round(v_, 6) for k_, v_ in ah.items()}
        okE = okE and all((ah[r] == 0) if r in hl else (ah[r] > 0) for r in HSETS['hall'])
    res['E_hide_exact'] = bool(okE)
    hall = read(C, a, q, [0], hide=(HSETS['hall'], rg))[0]; res['E_hide_all'] = hall; res['E_hide_changes'] = hall != base
    res['E_each_hide_differs'] = {hn: read(C, a, q, [0], hide=(hl, rg))[0] != base for hn, hl in HSETS.items()}
    res['D_after_reads_eq'] = bool(read(C, a, q, [0])[0] == base and same())   # the cache is unchanged by the hide and swap reads
    nrec = C.n[OWN_G[0]] - P0 - S; NKV_ = C.bk[OWN_G[0]].shape[1]; ar = lambda x0, m_: (x0 + torch.arange(m_, device=DEV))[None].expand(NKV_, -1)
    for li in OWN_G: C.gather(li, torch.cat([ar(0, P0), ar(P0 + S, nrec)], 1))   # physically remove the store entries
    rem = read(C, a, q, [0])[0]; res['E_removed'] = rem; res['E_hide_vs_removed_maxdiff'] = round(max(abs(x - y) for x, y in zip(hall, rem)), 4)
    res['E_removed_vs_plain_maxdiff'] = round(max(abs(x - y) for x, y in zip(rem, base)), 4); del C, full0, don2, ck
    for nm in ('age', 'shared'):
        C, a, _ = stream(F[:m], FID[:m], nm, 10 ** 9); res[f'F_{nm}_unlimited_eq_full'] = read(C, a, q, [0])[0] == mine; del C
        C, a, st = stream(F[:m], FID[:m], nm, 2048); res[f'small_budget_{nm}'] = dict(st, letters=read(C, a, q, [0])[0]); del C
    for nm, fac in LAYOUT.items():   # layout streams: owning layers with caches of different lengths
        C, a, st = stream(F[:m], FID[:m], nm, 1536); lens = {o: C.n[o] for o in OWN_G}; CAP['on'] = True; CAP['W'] = {}   # M 1536: the factor-2 layers evict too
        try: let = read(C, a, q, [0])[0]
        finally: CAP['on'] = False
        W = {r: CAP['W'][r][0].float() for r in HSETS['hall']}; CAP['W'] = {}; Qn = W[OWN_G[0]].shape[1]; del C
        nrec_ = min(st['kv_len']) - P0; left = st['positions'] - P0 - nrec_   # tokens that have left the recent window
        okL = (all(W[r].shape[2] == lens[OWNER[r]] + Qn for r in W) and all(float(torch.triu(W[r][:, :, -Qn:], 1).abs().max()) == 0 for r in W)
               and all(float(W[r][:, :, :lens[OWNER[r]]].sum()) > 0 for r in W) and all((st['store'][j] == 0) == (fac[j] == 0) for j in range(len(OWN_G)))
               and len(set(st['kv_len'])) > 1 and 0 < max(st['store']) < left)   # last condition: the factor-2 layers did evict
        res[f'G_{nm}'] = dict(st, letters=let, kv_sum=sum(st['kv_len']), kv_sum_uniform=len(OWN_G) * 1536, tokens_left_window=left, ok=bool(okL)); del W
    # pass rule: exact conditions only. E_hide_changes, D_other_changes and the hidden-vs-removed letter gap are recorded, not required.
    res['pass'] = bool(res['A_stream_matches_hf'] and res['B_unlimited_eq_full'] and res['C_hide_empty_eq'] and res['D_self_donor_eq'] and res['D_swap_store_is_donor']
                       and res['D_swap_outside_same'] and res['D_restored_exact'] and res['D_after_reads_eq'] and res['E_hide_exact']
                       and res['F_age_unlimited_eq_full'] and res['F_shared_unlimited_eq_full'] and all(res[f'G_{nm}']['ok'] for nm in LAYOUT))
    return res

# ---- gemma-3: PR #14 two-pass read (bayes_kl_gated) on Gemma 4. Formulas and constants as in PR #14 / m174.py; the timeline is summed in float64 on the CPU, so
# repeated reads are reproducible. One frame = one second, so the store's frame index (C.ochk) is the second of every stored entry.
ALPHA, BMAX, RSM, DPOW, CRLO, CRHI, TSPAD, DLO, DHI = 0.05, 3.0, 6, 0.5, 1.2, 10.0, 20.0, 0.35, 0.70   # PR #14 QDenoiseConfig defaults, nothing tuned for Gemma
ARMS = ('raw', 'raw_nogate', 'sub', 'sub_ts', 'other')
def judge_layers():
    """PR #14 select_mid_depth_judge_layers over the layers that own a store: 1-based relative depth in [DLO, DHI]."""
    sel = [li for li in OWN_G if DLO <= (li + 1) / NLAY <= DHI]
    return sel if sel else [min(OWN_G[1:], key=lambda li: (abs((li + 1) / NLAY - 0.5), -li))]
JL = judge_layers()
def cr_scale(cr): return 0.0 if cr <= CRLO else max(0.0, min(1.0, math.log(cr / CRLO) / math.log(CRHI / CRLO)))
def suffix_parts(q, k):
    """token ids of the question suffix and the number of leading ids that are question + options (the rest but the last = instruction + chat template)."""
    sid = tok.encode(qtext(q, k) + SUF, add_special_tokens=False); cut = qtext(q, k).rindex("\nAnswer with the option's letter")
    ids = tok.encode(qtext(q, k)[:cut], add_special_tokens=False); n = len(ids); ok = n <= len(sid) - 2 and sid[:n - 1] == ids[:n - 1]
    return sid, max(1, min(n, len(sid) - 2)), ok
def probe(C, a, q, k):
    """pass 1 = the plain read of option order k with the question's attention to the store recorded at the judge layers, summed over the query heads of a KV head."""
    sid, cl, ok = suffix_parts(q, k); CAP['on'] = True; CAP['W'] = {}
    try: let = read(C, a, q, [k])[k]; st = {}
    finally: CAP['on'] = False
    for li in JL:
        S = C.ochk[OWN_G.index(li)].shape[1]; w = CAP['W'][li][0][:, :, P0:P0 + S].double(); assert w.shape[1] == len(sid), (w.shape, len(sid))
        NKV = C.bk[li].shape[1]; w = w.reshape(NKV, NH // NKV, len(sid), S).sum(1).cpu()
        st[li] = (0.5 * (w[:, :cl].amax(1) + w[:, -1]), w[:, cl:-1].mean(1))   # (content + last) / 2 and the template part, each (NKV, S)
    CAP['W'] = {}; return let, st, ok
def residual(pc, pt, sub):
    if not sub: return pc, None
    lam = ((pc * pt).sum(-1, keepdim=True) / ((pt * pt).sum(-1, keepdim=True) + 1e-12)).clamp_min(0.0); return (pc - lam * pt).clamp_min(0.0), [round(float(x), 3) for x in lam.view(-1)]
def timeline(C, st, nC, sub):
    """PR #14 build_paramfree_chunk_timeline: attention per second, density norm, KL layer weights, triangular smoothing (radius RSM seconds)."""
    dist, kls, lams = {}, {}, {}
    for li, (pc, pt) in st.items():
        r, lams[li] = residual(pc, pt, sub); ci = C.ochk[OWN_G.index(li)].cpu().reshape(-1)
        cs = torch.zeros(nC, dtype=torch.float64).index_add_(0, ci, r.reshape(-1)); cn = torch.zeros(nC, dtype=torch.float64).index_add_(0, ci, torch.ones(len(ci), dtype=torch.float64))
        x = cs / (cn.pow(DPOW) + 1.0); t = float(x.sum()); p = x / t if t > 1e-12 else torch.full((nC,), 1.0 / nC, dtype=torch.float64); nz = p > 0
        dist[li] = p; kls[li] = max(0.0, math.log(max(2, nC)) + float((p[nz] * p[nz].log()).sum()))
    ks = sum(v_ + 1e-8 for v_ in kls.values()); ch = sum((kls[li] + 1e-8) / ks * dist[li] for li in dist)
    off = torch.arange(-RSM, RSM + 1, dtype=torch.float64); ker = 1.0 - off.abs() / (RSM + 1); ker = ker / ker.sum()
    ch = torch.nn.functional.conv1d(torch.nn.functional.pad(ch.view(1, 1, nC), (RSM, RSM), mode='replicate'), ker.view(1, 1, -1)).view(nC).clamp_min(0.0)
    return ch, dict(kl={str(li): round(kls[li], 3) for li in kls}, lam={str(li): lams[li] for li in lams})
def make_bias(C, ch, scr, gated=True):
    """PR #14 build_bayes_logprior_bias. Every layer that owns a store gets its bias; a layer that reads another layer's K/V (29 / 35 / 41 read 23) gets the owner's."""
    out = {}; gs = []; mn = mx = 0.0
    for j, li in enumerate(OWN_G):
        o = C.ochk[j].cpu(); no = o.shape[1]
        if no <= 1 or scr <= 0: continue
        w = ch[o]; rs = w.sum(1, keepdim=True); pi = torch.where(rs > 1e-12, w / rs.clamp_min(1e-12), torch.full_like(w, 1.0 / no))
        kl = (math.log(no) + (pi * pi.clamp_min(1e-30).log()).sum(1, keepdim=True)).clamp_min(0.0); g = 1.0 - torch.exp(-kl) if gated else torch.ones_like(kl)
        b = scr * g * torch.log((1.0 - ALPHA) * pi * no + ALPHA).clamp(-BMAX, BMAX)
        gs.append(float(g.mean())); mn = min(mn, float(b.min())); mx = max(mx, float(b.max())); b = b.float().to(DEV)
        for r in READERS[li]: out[r] = (P0, b)
    return out, dict(g=round(sum(gs) / max(1, len(gs)), 4), bmin=round(mn, 3), bmax=round(mx, 3))
_TS = r"(?:(?:\d{1,2}:)?\d{1,2}:\d{2})"   # PR #14's timestamp rule, sub_ts arm only
_TS_RANGE = re.compile(rf"(?<!\d)({_TS})\s*(?:-|–|—|~|to)\s*({_TS})(?!\d)", re.IGNORECASE); _TS_ONE = re.compile(rf"(?<!\d)({_TS})(?!\d)")
def _ts(s):
    p = [int(x) for x in s.split(':')]
    if p[-1] >= 60 or (len(p) == 3 and p[1] >= 60): return None
    return float(p[0] * 60 + p[1]) if len(p) == 2 else float(p[0] * 3600 + p[1] * 60 + p[2])
def parse_ts(stem, mxs):
    iv = []; used = []
    for m in _TS_RANGE.finditer(stem):
        x, y = _ts(m.group(1)), _ts(m.group(2))
        if x is None or y is None: continue
        x, y = min(x, y), max(x, y)
        if x <= mxs + 15.0: iv.append((x, y)); used.append(m.span())
    for m in _TS_ONE.finditer(stem):
        if any(u <= m.start() and m.end() <= w for u, w in used): continue
        x = _ts(m.group(1))
        if x is not None and x <= mxs + 15.0: iv.append((x, x))
    return iv
def ts_boost(ch, iv):
    t = torch.arange(len(ch), dtype=torch.float64); m = torch.zeros(len(ch), dtype=torch.bool)
    for x, y in iv: m |= (t >= x - TSPAD) & (t <= y + TSPAD)
    return torch.where(m, ch + max(float(ch.max()) * 1.5, 1e-4), ch)
def enrich(C, st, q, nC):
    """offline diagnostic (uses the annotated evidence span, never the read): share of the attention on the evidence seconds / share of the stored entries there."""
    ea, eb = q.get('ev_a'), q.get('ev_b')
    if ea is None or eb is None or not 0 <= float(eb) - float(ea) <= 120: return None   # 13 LVBench questions have the end before the start: left out
    lo = int(math.floor(float(ea))); hi = max(int(math.ceil(float(eb))), lo + 1); out = {}
    if lo >= nC: return None
    for li, (pc, pt) in st.items():
        o = C.ochk[OWN_G.index(li)].cpu(); m = (o >= lo) & (o < hi); sh = float(m.double().mean())
        f = lambda r: round(float((r * m).sum() / r.sum().clamp_min(1e-30)) / sh, 4)
        out[str(li)] = None if sh == 0 else [f(residual(pc, pt, False)[0]), f(residual(pc, pt, True)[0])]
    return out
def two_pass(C, a, qs, nC, name, LG, META):
    """all biased reads on one store; the cache is not changed. Letters go to LG[question]['<store>.<arm>@o<k>']."""
    S = max(o.shape[1] for o in C.ochk); nrec = C.n[OWN_G[0]] - P0 - C.ochk[0].shape[1]; cr = a / max(1, S + nrec); scr = cr_scale(cr); TL = {}
    nk = lambda q: range(min(len(q['options']), 4)); info = dict(cr=round(cr, 2), cr_scale=round(scr, 4), judge=JL, probe_eq=0, probe_n=0, prefix_ok=0)
    if S <= 1 or scr <= 0:   # the store holds (nearly) the whole video: PR #14 bypasses, every arm is the plain read
        for q in qs:
            for k in nk(q):
                for arm in ARMS: LG[q['id']][f'{name}.{arm}@o{k}'] = LG[q['id']][f'{name}@o{k}']
        return dict(info, bypass=True)
    for q in qs:
        iv = parse_ts(q['question'], float(nC)); mt = META[q['id']][name] = dict(n_ts=len(iv))
        for k in nk(q):
            let, st, ok = probe(C, a, q, k); info['probe_eq'] += int(let == LG[q['id']][f'{name}@o{k}']); info['probe_n'] += 1; info['prefix_ok'] += int(ok)
            r, mr = timeline(C, st, nC, False); s, ms = timeline(C, st, nC, True); TL[(q['id'], k)] = dict(raw=r, sub=s, ts=ts_boost(s, iv) if iv else None)
            if k == 0: mt.update(raw=mr, sub=ms, enrich=enrich(C, st, q, nC))
    for n_, q in enumerate(qs):
        qo = qs[(n_ + max(1, len(qs) // 2)) % len(qs)]; mt = META[q['id']][name]; mt['other_id'] = qo['id'] if len(qs) > 1 else None   # not the next question: same part of the video
        for k in nk(q):
            T = TL[(q['id'], k)]; To = TL.get((qo['id'], k)) if len(qs) > 1 else None
            for arm, tl, gated in (('raw', T['raw'], True), ('raw_nogate', T['raw'], False), ('sub', T['sub'], True), ('sub_ts', T['ts'], True), ('other', To and To['sub'], True)):
                key = f'{name}.{arm}@o{k}'
                if tl is None:
                    if arm == 'sub_ts': LG[q['id']][key] = LG[q['id']][f'{name}.sub@o{k}']   # no time in the stem: the sub read
                    continue
                b, bi = make_bias(C, tl, scr, gated); LG[q['id']][key] = read(C, a, q, [k], bias=b)[k]
                if k == 0: mt[arm + '_bias'] = bi
    return info
def checks_read(F, FID, q):
    """first video of a job, first 32 frames, small budget, on both stores: the bias reaches the right layers, heads and columns and nothing else changes."""
    m = min(NCHK, len(FID)); res = {}; oks = []
    C, a, _ = stream(F[:m], FID[:m], 'full', 0); full = read(C, a, q, [0])[0]; KF = C.bk[OWN_G[0]][0, :, :C.n[OWN_G[0]]].clone(); del C   # keys of every stream token in the first full-attention layer
    fof = torch.cat([torch.full((len(f_),), t, dtype=torch.long) for t, f_ in enumerate(FID[:m])]).to(DEV)   # second of every frame token (stream position - P0)
    for nm in ('ours', 'rand'):
        r = {}; C, a, _ = stream(F[:m], FID[:m], nm, 10 ** 9); r['unlimited_eq_full'] = read(C, a, q, [0])[0] == full; del C
        C, a, st = stream(F[:m], FID[:m], nm, 2048); S = st['store'][0]; base = read(C, a, q, [0])[0]; NKV = C.bk[OWN_G[0]].shape[1]; assert S > 1
        k0 = {li: (C.bk[li][:, :, :C.n[li]].clone(), C.bv[li][:, :, :C.n[li]].clone()) for li in OWN_G}
        # the store columns really are the tokens and seconds the bookkeeping says: token index -> second for every layer; keys = the full stream's keys in the first full layer
        r['ochk_ok'] = all(torch.equal(fof[C.otok[j] - P0], C.ochk[j]) for j in range(len(OWN_G))) and all(torch.equal(C.bk[OWN_G[0]][0, h, P0:P0 + S], KF[h, C.otok[0][h]]) for h in range(NKV))
        let, ps, ok = probe(C, a, q, 0); r['probe_eq'] = let == base; r['content_prefix_ok'] = bool(ok)
        const = lambda x: {rd_: (P0, torch.full((NKV, S), x, device=DEV)) for li in OWN_G for rd_ in READERS[li]}
        r['zero_bias_eq'] = read(C, a, q, [0], bias=const(0.0))[0] == base
        bu, iu = make_bias(C, torch.ones(m, dtype=torch.float64), 1.0, gated=False); r['uniform_eq'] = read(C, a, q, [0], bias=bu)[0] == base and max(abs(iu['bmin']), abs(iu['bmax'])) < 1e-6
        r['inf_bias_eq_hidden'] = read(C, a, q, [0], bias=const(float('-inf')))[0] == read(C, a, q, [0], hide=(HSETS['hall'], (P0, P0 + S)))[0]
        c0 = int(C.ochk[0][0, S // 2]); oh = torch.zeros(m, dtype=torch.float64); oh[c0] = 1.0; bo, _i = make_bias(C, oh, 1.0, gated=False)
        r['onehot_cols_ok'] = set(bo) == set(HSETS['hall']) and all(torch.equal(bo[rd_][1] > 1e-6, C.ochk[j] == c0) for j, li in enumerate(OWN_G) for rd_ in READERS[li])
        # exact effect in the first full-attention layer (its input does not depend on the bias): new weight = w * exp(b) / sum. b differs per KV head and column.
        gen = torch.Generator().manual_seed(1); br = {li: (torch.rand(NKV, S, generator=gen) * 4 - 2).to(DEV) for li in OWN_G}; l0 = OWN_G[0]
        def att(b):
            CAP['on'] = True; CAP['W'] = {}
            try: x = read(C, a, q, [0], bias=b)[0]
            finally: CAP['on'] = False
            w = CAP['W'][l0][0].float(); CAP['W'] = {}; return x, w
        _x, w0 = att(None); xr, w1 = att({rd_: (P0, br[li]) for li in OWN_G for rd_ in READERS[li]}); e = w0.clone(); e[..., P0:P0 + S] *= br[l0].exp().repeat_interleave(NH // NKV, 0)[:, None, :]
        e = e / e.sum(-1, keepdim=True); r['bias_effect_maxdiff'] = round(float((e - w1).abs().max()), 5); r['bias_moves_weights'] = round(float((w0 - w1).abs().max()), 5)
        r['bias_effect_ok'] = r['bias_effect_maxdiff'] < 0.02 and r['bias_moves_weights'] > 2 * r['bias_effect_maxdiff']; r['random_bias_changes_letters'] = xr != base
        r['cache_unchanged'] = all(torch.equal(C.bk[li][:, :, :C.n[li]], k0[li][0]) and torch.equal(C.bv[li][:, :, :C.n[li]], k0[li][1]) for li in OWN_G) and read(C, a, q, [0])[0] == base
        r['ok'] = all(r[x] for x in ('unlimited_eq_full', 'ochk_ok', 'probe_eq', 'content_prefix_ok', 'zero_bias_eq', 'uniform_eq', 'inf_bias_eq_hidden', 'onehot_cols_ok', 'bias_effect_ok', 'cache_unchanged'))
        res[nm] = r; oks.append(r['ok']); del C, k0
    res['pass'] = all(oks); return res

QALL = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl' if args.bench == 'lvbench' else f'{B}/data/videomme/vmme_stream.jsonl')]
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos'] if args.bench == 'lvbench' and args.vset == 'sub20' else sorted({q['video_rel'] for q in QALL})
if args.videos: mine_v = args.videos.split(',')
else: mine_v = VALL[args.part::args.nparts]
SEL = [x for x in args.streams.split(',') if x]; assert set(SEL) <= {'native32', 'full', 'ours', 'rand', 'recent', 'age', 'shared'} | set(LAYOUT), SEL
print('bench', args.bench, 'videos', len(mine_v), 'questions', sum(q['video_rel'] in mine_v for q in QALL), 'gpu', torch.cuda.get_device_name(0), 'M', args.M, 'streams', SEL, flush=True)
FIRST = [True]; DON = {'kv': None, 'v': None, 'nF': None}; PEND = []
def finish(R):
    v, qs, LG = R['v'], R['qs'], R['LG']
    rows = [dict(kind='q', id=q['id'], video=v, task=q['task'], track=q.get('track'), domain=q.get('domain'), n=len(q['options']), gt=q['gt'], realtime=q['realtime'], lg=LG[q['id']], meta=R['META'][q['id']]) for q in qs]
    names = sorted({k.split('@')[0] for k in LG[qs[0]['id']]})
    right = {nm: sum(int(np.argmax(LG[q['id']][f'{nm}@o0'])) == q['gt'] for q in qs) for nm in names}
    summ = dict(kind='v', video=v, nF=R['nF'], nper=R['nper'], tok_per_frame=R['tpf'], sec=R['sec'], stats=R['ST'], checks=R['SM'], read=R['RI'], M=args.M, WN=WN, donor=R['donor'], donor_nF=R['donor_nF'],
                gb_peak=R['gb'], gpu=torch.cuda.get_device_name(0), job=os.environ.get('SLURM_JOB_ID'), total=R['total'])
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r in rows + [summ]: fo.write(json.dumps(r) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'frames', R['nF'], 'q', len(qs), 'sec', R['sec'], 'total', R['total'], 'gb', R['gb'], 'kv', {k: s['kv_len'][0] for k, s in R['ST'].items()}, 'donor', R['donor'], 'right_o0', right, flush=True)
def other_into(R, C, a, S):
    for qid, o in swap_read(C, a, R['qs'], S, DON['kv']).items():
        for k, x in o.items(): R['LG'][qid][f'ours.othervid@o{k}'] = x
    R['donor'] = DON['v']; R['donor_nF'] = DON['nF']
def flush_pend(last=False):
    for R in list(PEND):
        if DON['v'] != R['v'] or last:
            C, a, S = R['keep']
            if DON['v'] != R['v']:
                try: other_into(R, C, a, S)
                except torch.OutOfMemoryError: print('OOM in the deferred other-video read of', R['v'], '(written without it)', flush=True)
            del C; R.pop('keep'); PEND.remove(R); finish(R)
VDIR = os.environ.get('SMT_VIDEO_DIR', '')   # set it when the videos are not at the paths written in the question file
vpath = lambda p: os.path.join(VDIR, os.path.basename(p)) if VDIR else p
def one(v):
    qs = [q for q in QALL if q['video_rel'] == v]; t0 = time.time(); torch.cuda.reset_peak_memory_stats(); sec = {}; SM = {}
    nF = int(max(q['realtime'] for q in qs)); nF = min(nF, args.maxsec) if args.maxsec else nF
    F, first = load(vpath(qs[0]['video']), nF); nF = F.shape[0]; nper = F.shape[1]; FID = [frame_ids(t, t == 0, nper) for t in range(nF)]; sec['prep'] = round(time.time() - t0, 1)
    if FIRST[0]:
        SM = checks(F, FID, qs[0], first, nper); print('CHECK', json.dumps(SM), flush=True)
        SM['read'] = checks_read(F, FID, qs[0]); print('CHECK_READ', json.dumps(SM['read']), flush=True)
        if not (SM['pass'] and SM['read']['pass']): print('CHECK FAILED, stopping'); sys.exit(3)   # 3 = failed check, as in the GPU handoff
        FIRST[0] = False   # only after both checks: an OOM inside them must not leave later videos unchecked
    LG = {q['id']: {} for q in qs}; META = {q['id']: {} for q in qs}; RI = {}; ST = {}; R = dict(v=v, qs=qs, LG=LG, META=META, RI=RI, donor=None, donor_nF=None); keep = None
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
        S = st['store'][0]
        if name in ('ours', 'rand', 'recent'):
            t2 = time.time(); RI[name] = two_pass(C, a, qs, nF, name, LG, META); sec['two_pass_' + name] = round(time.time() - t2, 1)
        if args.extra and name == 'ours' and S > 0:
            t2 = time.time(); assert all(C.n[li] == P0 + S + (C.n[OWN_G[0]] - P0 - S) for li in OWN_G) and all(s_ == S for s_ in st['store'])
            for hn, hl in HSETS.items():
                for q in qs:
                    for k, x in read(C, a, q, hide=(hl, (P0, P0 + S))).items(): LG[q['id']][f'ours.{hn}@o{k}'] = x
            mine_s = snap(C, S)
            if DON['kv'] is not None: other_into(R, C, a, S)
            else: keep = (C, a, S)   # first video of this job: its other-video read waits for the next video's store
            DON['kv'] = mine_s; DON['v'] = v; DON['nF'] = nF; sec['reads_extra'] = round(time.time() - t2, 1)
            flush_pend()   # an earlier video that waited for a donor is read and written now
        del C; torch.cuda.empty_cache()
    R.update(ST=ST, sec=sec, SM=SM, nF=nF, nper=nper, tpf=len(FID[1]) if nF > 1 else len(FID[0]), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    del F
    if keep is not None: R['keep'] = keep; PEND.append(R)
    else: finish(R)
    flush_pend()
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
flush_pend(last=True)
left = [v for v in mine_v if not os.path.exists(f'{OD}/{v}.jsonl')]
if left: print('NOT FINISHED', left, flush=True); sys.exit(4)
print('ALL_DONE_GEMMA3R', flush=True)
