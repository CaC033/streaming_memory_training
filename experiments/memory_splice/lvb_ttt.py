"""LVBench: text TTT (self-captions -> LoRA) combined with the visual detail store, all asked at video end with the 4K window.
Captions from lvb_cap.py (each 16 s chunk described alone). LoRA (r16, MLP of all layers + full-attention q/k/v/o) is trained by next-token loss on
"From mm:ss to mm:ss: caption" chunk by chunk in time order (steps per chunk), and is active only on question tokens (window/store KV computed without it).
Pre-registered: own - other-video LoRA < +0.03 -> stop; store+LoRA - store < +0.02 or CI incl 0 -> no fusion gain; LoRA must beat retrieved captions
overall or on integration types (counting / order / summary) to justify TTT; no loss on detail types vs store alone."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true'); ap.add_argument('--cap', default='results/lvb_cap'); ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--steps', type=int, default=4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--topk', type=int, default=12); ap.add_argument('--qa', default='results/lvb_selfqa')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; FRACS = [0.05]
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
vids = args.videos.split(':') if args.videos else sorted(byv)
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vids_ = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids_, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = dict(inp); inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache):
    st = {}
    for i, L in enumerate(cache.layers):
        if i in FULL: st[i] = L.keys.shape[2]
        else: st[i] = (L.recurrent_states.clone(), L.conv_states.clone())
    return st
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    st2 = {i: (st[i] if i not in FULL else st[i]) for i in st}; restore(cache, st2); return lg
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
import re, collections
ON = [False]
class LoRALin(torch.nn.Module):
    def __init__(s, base, r, alpha=32):
        super().__init__(); s.base = base; s.sc = alpha / r
        s.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=DEV, dtype=torch.float32) / math.sqrt(base.in_features))
        s.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=DEV, dtype=torch.float32))
    @property
    def weight(s): return s.base.weight
    @property
    def bias(s): return s.base.bias
    @property
    def in_features(s): return s.base.in_features
    @property
    def out_features(s): return s.base.out_features
    def forward(s, x):
        y = s.base(x)
        if ON[0]: y = y + ((x.float() @ s.A.t()) @ s.B.t() * s.sc).to(y.dtype)
        return y
LORA = []
for i, layer in enumerate(lm.layers):
    for nm in ['gate_proj', 'up_proj', 'down_proj']:
        m = LoRALin(getattr(layer.mlp, nm), args.rank); setattr(layer.mlp, nm, m); LORA.append(m)
    if hasattr(layer, 'self_attn'):
        for nm in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            m = LoRALin(getattr(layer.self_attn, nm), args.rank); setattr(layer.self_attn, nm, m); LORA.append(m)
for p in model.parameters(): p.requires_grad_(False)
def lora_reset():
    g = torch.Generator(device=DEV).manual_seed(0)
    for m in LORA:
        m.A.data = torch.randn(m.A.shape, device=DEV, generator=g) / math.sqrt(m.A.shape[1]); m.B.data.zero_(); m.A.requires_grad_(True); m.B.requires_grad_(True)
def lora_get(): return [(m.A.detach().cpu().clone(), m.B.detach().cpu().clone()) for m in LORA]
def lora_set(st):
    for m, (a, b) in zip(LORA, st): m.A.data = a.to(DEV).clone(); m.B.data = b.to(DEV).clone()
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def cap_texts(C): return [f'From {mmss(a)} to {mmss(b)}: {c}' for (a, b), c in zip(C['chunk_times'], C['captions'])]
def ntp_step(opt, text):
  with torch.enable_grad():
    return _ntp_step(opt, text)
def _ntp_step(opt, text):
    ids = torch.tensor(proc.tokenizer.encode(text, add_special_tokens=False), device=DEV)[None]
    e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
    ON[0] = True
    h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
    loss = F.cross_entropy(model.lm_head(h[0, :-1]).float(), ids[0, 1:]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([q for m in LORA for q in (m.A, m.B)], 1.0); opt.step(); ON[0] = False
    return float(loss)
SUFFIX = "\nAnswer with the option's letter from the given choices directly."
def sft_step(opt, qtext, letter):
  with torch.enable_grad():
    pre = proc.tokenizer.apply_chat_template([{'role': 'user', 'content': qtext + SUFFIX}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = proc.tokenizer.encode(pre, add_special_tokens=False); b = proc.tokenizer.encode(letter, add_special_tokens=False)
    ids = torch.tensor(a + b, device=DEV)[None]; e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
    ON[0] = True; h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
    loss = F.cross_entropy(model.lm_head(h[0, len(a) - 1:-1]).float(), ids[0, len(a):]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([q for m in LORA for q in (m.A, m.B)], 1.0); opt.step(); ON[0] = False
    return float(loss)
def train_online_qa(texts, qas):   # per chunk in time order: 1 step on the description, 2 steps on each self-generated QA (~1:4 as NKR's 2:8)
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []; lq = []
    for t, qq in zip(texts, qas):
        ls.append(ntp_step(opt, t))
        for qt, L in qq:
            for _ in range(2): lq.append(sft_step(opt, qt, L))
    return ls, lq
def train_offline_qa(texts, qas, epochs=2):
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []; lq = []
    items = [('d', t) for t in texts] + [('q', x) for qq in qas for x in qq]
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(len(items)):
            k, x = items[i]
            if k == 'd': ls.append(ntp_step(opt, x))
            else: lq.append(sft_step(opt, x[0], x[1]))
    return ls, lq
def train_online(texts):          # chunk by chunk in time order, `steps` updates per caption (streaming-equivalent)
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []
    for t in texts:
        for _ in range(args.steps): ls.append(ntp_step(opt, t))
    return ls
def train_offline(texts, epochs=5):
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(len(texts)): ls.append(ntp_step(opt, texts[i]))
    return ls
def tfidf_top(texts, q, k):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d in docs for w in d); qw = set(tok(q))
    sc = [sum((d[w] / max(1, sum(d.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d) for d in docs]
    return sorted(np.argsort(sc)[::-1][:k].tolist())
def ask_lora(S, cache, mem, mp, q, on):
    ON[0] = on
    with torch.no_grad(): r = ask(S, cache, mem, mp, q)
    ON[0] = False; return r
donor = None
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = None if args.no_full else copy.deepcopy(c0); win = []; use = {}
    store = {f: [] for f in FRACS}; store_rand = []; g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            if cA is not None: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                        order = u.topk(o1 - o0).indices
                        for f in FRACS:
                            idx = order[:max(1, round(f * (o1 - o0)))].sort().values + o0
                            store[f].append([(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL])
                        idx = torch.randperm(o1 - o0, device=DEV, generator=g)[:max(1, round(0.05 * (o1 - o0)))].sort().values + o0
                        store_rand.append([(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL])
                apply_keep(cache, win, keep, P); win = keep
        cat = lambda parts: None if not parts else [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
        mems = {f'stored later-use {int(f * 100)}%': cat(store[f]) for f in FRACS}; pass
        mp = maxpos(S, nC - 1); t2 = time.time()
        C = json.load(open(f'{args.cap}/{v}.json')); texts = cap_texts(C); assert len(texts) == nC, (len(texts), nC)
        store5 = mems['stored later-use 5%']; t3 = time.time()
        QA = json.load(open(f'{args.qa}/{v}.json'))['qas']; assert len(QA) == nC
        ls_on, lq_on = train_online_qa(texts, QA); torch.cuda.synchronize(); t4 = time.time(); own_on = lora_get()
        ls_off, lq_off = train_offline_qa(texts, QA); t5 = time.time(); own_off = lora_get()
        for x in byv[v]:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={})
            top = tfidf_top(texts, q, args.topk)
            q_ret = 'Notes written while watching earlier parts of the video:\n' + '\n'.join(texts[i] for i in top) + '\n' + q
            q_all = 'Notes written while watching the video:\n' + '\n'.join(texts) + '\n' + q
            r['res']['window only'] = ask_lora(S, cache, None, mp, q, False)
            r['res']['window + visual store 5%'] = ask_lora(S, cache, store5, mp, q, False)
            r['res']['window + visual store + retrieved captions'] = ask_lora(S, cache, store5, mp, q_ret, False)
            r['res']['window + visual store + all captions (exceeds window)'] = ask_lora(S, cache, store5, mp, q_all, False)
            lora_set(own_on)
            r['res']['window + caption LoRA (online)'] = ask_lora(S, cache, None, mp, q, True)
            r['res']['window + visual store + caption LoRA (online)'] = ask_lora(S, cache, store5, mp, q, True)
            r['res']['window + visual store + retrieved captions + caption LoRA (online)'] = ask_lora(S, cache, store5, mp, q_ret, True)
            lora_set(own_off)
            r['res']['window + caption LoRA (offline 2 epochs)'] = ask_lora(S, cache, None, mp, q, True)
            r['res']['window + visual store + caption LoRA (offline 2 epochs)'] = ask_lora(S, cache, store5, mp, q, True)
            if donor is not None:
                lora_set(donor)
                r['res']['window + caption LoRA (online, other video)'] = ask_lora(S, cache, None, mp, q, True)
                r['res']['window + visual store + caption LoRA (online, other video)'] = ask_lora(S, cache, store5, mp, q, True)
            r['n_store'] = int(store5[0][0].shape[2]); r['n_ret_tokens'] = len(proc.tokenizer.encode(q_ret)); r['n_all_tokens'] = len(proc.tokenizer.encode(q_all))
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        donor = own_on
        fo.write(json.dumps(dict(video=v, kind='ttt', loss_online_first=round(float(np.mean(ls_on[:args.steps * 5])), 3), loss_online_last=round(float(np.mean(ls_on[-args.steps * 5:])), 3),
                                 loss_offline_last=round(float(np.mean(ls_off[-len(texts) // 2:])), 3), qa_loss_online_first=round(float(np.mean(lq_on[:20])), 3), qa_loss_online_last=round(float(np.mean(lq_on[-20:])), 3), qa_loss_offline_last=round(float(np.mean(lq_off[-50:])), 3), n_qa=len(lq_on) // 2, sec_train_online_per_chunk=round((t4 - t3) / nC, 3), sec_train_offline=round(t5 - t4, 1))) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'build %.0fs stream %.0fs q %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, store, store_rand, mems, S, store5; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
