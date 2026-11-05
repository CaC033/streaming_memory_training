"""ovo-59 shared code: item sets (CPU, deterministic) + model/LoRA helpers (GPU, imported lazily)."""
import json, re, zlib, numpy as np
STOP = set('the a an of and or in on at to with for from by is are was were be been his her their its this that these those into over under near some one two who what which while as it he she they them there out up down off very'.split())
def norm(s): return ' '.join(w for w in re.findall(r'[a-z0-9]+', s.lower()) if w not in ('a', 'an', 'the'))
def cw(s): return [w for w in re.findall(r'[a-z0-9]+', s.lower()) if len(w) >= 3 and w not in STOP]
def true_in(ans, cap):       # all content words of the answer appear in the caption -> treat as true for that moment
    w = cw(ans); c = set(re.findall(r'[a-z0-9]+', cap.lower())); return len(w) > 0 and all(x in c for x in w)
TYPES = ['person', 'object', 'action', 'text', 'color', 'place', 'number']
META = re.compile(r'\b(duration|how long|seconds?|described|description|clip|video segment|camera)\b', re.I)
def parse(s):
    """Blocks start at each 'F<k> type:' line (the model often reuses the label F1)."""
    out = []
    for blk in re.split(r'\n(?=\s*F\d+\s*type\s*:)', '\n' + s)[1:]:
        g = {f: re.search(rf'F\d+\s*{f}\s*:\s*(.+)', blk, re.I) for f in ['type', 'question', 'reworded', 'answer', 'wrong']}
        if not all(g.values()): continue
        ty = g['type'].group(1).strip().lower().strip('.* '); ty = next((t for t in TYPES if t in ty), 'other')
        w = [x.strip().strip('.') for x in g['wrong'].group(1).split(';') if x.strip()]
        it = dict(type=ty, q=g['question'].group(1).strip(), q2=g['reworded'].group(1).strip(), a=g['answer'].group(1).strip().strip('.'), w=w[:3])
        if META.search(it['q']) or META.search(it['a']): continue
        out.append(it)
    return out
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def valid(it): return it['q'] and it['q2'] and it['a'] and 0 < len(it['a'].split()) <= 8 and len(cw(it['a'])) > 0
def pick(a, t, ty, pool, caps, rng, k=3, exclude=()):
    na = norm(a); cand = []
    for s, b, tb in pool:
        if s == t or tb != ty: continue
        nb = norm(b)
        if nb == na or nb in na or na in nb or not cw(b) or nb in exclude: continue
        if true_in(b, caps[t]) or true_in(a, caps[s]): continue
        cand.append((s, b, nb))
    if len(cand) < k: return None
    out, seen, srcs = [], set(), set()
    for i in rng.permutation(len(cand)):
        s, b, nb = cand[i]
        if nb in seen or s in srcs: continue
        out.append((s, b)); seen.add(nb); srcs.add(s)
        if len(out) == k: return out
    for i in rng.permutation(len(cand)):           # allow repeated source chunk if needed
        s, b, nb = cand[i]
        if nb in seen: continue
        out.append((s, b)); seen.add(nb)
        if len(out) == k: return out
    return None
LET = 'ABCD'
def mkq(times, t, q, opts):
    a, b = times[t]; return f'Question: In the video, from {mmss(a)} to {mmss(b)}: {q}\n' + '\n'.join(f'({L}) {o}' for L, o in zip(LET, opts))
def shuffle(correct, wrongs, rng):
    opts = [correct] + list(wrongs); perm = rng.permutation(4); opts = [opts[j] for j in perm]; return opts, int(np.where(perm == 0)[0][0])
def build_sets(D, v):
    """D = results/r59/qa/<v>.json. Returns train list (time order) and eval dict R/N/T. Streaming rule: training distractors only from earlier chunks."""
    caps, times = D['captions'], D['chunk_times']; n = len(caps); rng = np.random.default_rng(zlib.crc32(v.encode()))
    its = [[x for x in parse(D['raw'][t]) if valid(x)] for t in range(n)]
    train, used = [], {}
    for t in range(n):                                         # 2 chunks per 32 s window, 1 question per chunk -> <= 2 per window
        past = [(s, x['a'], x['type']) for s in range(t) for x in its[s]]
        for j, x in enumerate(its[t]):
            fab = [w for w in x['w'] if norm(w) != norm(x['a']) and w.strip()]
            if len(set(map(norm, fab))) < 3: continue
            hd = pick(x['a'], t, x['type'], past, caps, rng)
            if hd is None: continue
            o_h, c_h = shuffle(x['a'], [b for _, b in hd], rng)
            o_f, c_f = shuffle(x['a'], fab[:3], rng)
            sh_tgt = int(rng.choice([i for i in range(4) if i != c_h]))     # time-shuffled label: target = an option from another moment
            train.append(dict(t=t, j=j, type=x['type'], a=x['a'], hard=mkq(times, t, x['q'], o_h), c_hard=c_h, src_hard=[s for s, _ in hd],
                              fab=mkq(times, t, x['q'], o_f), c_fab=c_f, c_shuf=sh_tgt)); used[t] = j; break
    trained_ans = [(d['t'], d['a'], d['type']) for d in train]
    untrained = [(t, x['a'], x['type']) for t in range(n) for j, x in enumerate(its[t]) if used.get(t) != j]
    ev = dict(R=[], N=[], T=[])
    for d in train:
        x = its[d['t']][d['j']]; ex = set(norm(b) for b in re.findall(r'\(\w\) (.+)', d['hard']))
        hd = pick(x['a'], d['t'], x['type'], trained_ans, caps, rng, exclude=ex - {norm(x['a'])})
        if hd is not None:
            o, cidx = shuffle(x['a'], [b for _, b in hd], rng); srcs = [s for s, _ in hd]
            ev['R'].append(dict(t=d['t'], type=x['type'], text=mkq(times, d['t'], x['q2'], o), c=cidx, src=srcs, latest=int(d['t'] > max(srcs))))
        ev['T'].append(dict(t=d['t'], type=x['type'], text=d['hard'], c=d['c_hard'], src=d['src_hard'], latest=1))
    for t in range(n):
        for j, x in enumerate(its[t]):
            if used.get(t) == j: continue
            hd = pick(x['a'], t, x['type'], untrained, caps, rng)
            if hd is None: continue
            o, cidx = shuffle(x['a'], [b for _, b in hd], rng); srcs = [s for s, _ in hd]
            ev['N'].append(dict(t=t, type=x['type'], text=mkq(times, t, x['q'], o), c=cidx, src=srcs, latest=int(t > max(srcs)))); break
    return train, ev
# ---------------- GPU side
def load_model():
    global torch, F, math, model, proc, lm, DEV, LORA, ON, LID
    import torch, math, torch.nn.functional as F
    from transformers import AutoProcessor, AutoModelForImageTextToText
    MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'; DEV = 'cuda'
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
    lm = model.model.language_model
    for p in model.parameters(): p.requires_grad_(False)
    ON = [False]
    class LoRALin(torch.nn.Module):
        def __init__(s, base, r, alpha=32):
            super().__init__(); s.base = base; s.sc = alpha / r
            s.A = torch.nn.Parameter(torch.zeros(r, base.in_features, device=DEV, dtype=torch.float32)); s.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=DEV, dtype=torch.float32))
        @property
        def weight(s): return s.base.weight
        def forward(s, x):
            y = s.base(x)
            if ON[0]: y = y + ((x.float() @ s.A.t()) @ s.B.t() * s.sc).to(y.dtype)
            return y
    LORA = []
    for i in (15, 19, 23):                                        # MLP of the full-attention blocks within layers 15-23
        assert lm.config.layer_types[i] == 'full_attention'
        for nm in ['gate_proj', 'up_proj', 'down_proj']:
            m = LoRALin(getattr(lm.layers[i].mlp, nm), 16); setattr(lm.layers[i].mlp, nm, m); LORA.append(m)
    LID = [proc.tokenizer.encode(L, add_special_tokens=False) for L in LET]; assert all(len(x) == 1 for x in LID); LID = [x[0] for x in LID]
    return sum(m.A.numel() + m.B.numel() for m in LORA)
SUFFIX = "\nAnswer with the option's letter from the given choices directly."
def enc(text):
    pre = proc.tokenizer.apply_chat_template([{'role': 'user', 'content': text + SUFFIX}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return proc.tokenizer.encode(pre, add_special_tokens=False)
def last_logits(ids):
    ids = torch.tensor(ids, device=DEV)[None]; e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
    h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
    return model.lm_head(h[0, -1]).float()
def lora_reset():
    g = torch.Generator(device=DEV).manual_seed(0)
    for m in LORA:
        m.A.data = torch.randn(m.A.shape, device=DEV, generator=g) / math.sqrt(m.A.shape[1]); m.B.data.zero_(); m.A.requires_grad_(True); m.B.requires_grad_(True)
def lora_get(): return [(m.A.detach().cpu().clone(), m.B.detach().cpu().clone()) for m in LORA]
def lora_set(st):
    for m, (a, b) in zip(LORA, st): m.A.data = a.to(DEV).clone(); m.B.data = b.to(DEV).clone()
def train_seq(items, lr=1e-4, steps=2):
    lora_reset(); ps = [q for m in LORA for q in (m.A, m.B)]; opt = torch.optim.AdamW(ps, lr=lr, weight_decay=0.0); ls = []
    for text, c in items:
        ids = enc(text)
        for _ in range(steps):
            with torch.enable_grad():
                ON[0] = True; lg = last_logits(ids); loss = F.cross_entropy(lg[None], torch.tensor([LID[c]], device=DEV))
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); ON[0] = False
            ls.append(float(loss))
    return ls
def score(text, on):
    ON[0] = on
    with torch.no_grad(): lg = last_logits(enc(text))
    ON[0] = False
    return lg[LID].log_softmax(0).cpu().numpy().round(4).tolist()
