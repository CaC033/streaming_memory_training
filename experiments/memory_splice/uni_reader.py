"""Unified KV design, step 2: read the bounded store in place (no re-encoding) and test whether the positive pieces stack.
Per video (results/ucache): window cache + carried DeltaNet state, most-used single tokens, grouped real representatives with counts (count n read as
n copies of the representative = +log n on its attention score). Reader = LoRA r16 on q/k/v/o of the 8 full-attention layers, active only on question
tokens, loss KL to the full-KV teacher (results/lvb_seg 'full KV') + 0.5 CE, 4 epochs, lr 1e-4, best epoch on 5 held-out training videos.
Two folds by video (results/lab3_folds.json); per fold two readers: trained with grouped store 4096, trained with most-used tokens 4096.
Pre-registered: stacking holds if reader+grouped4096 - base+grouped4096 >= +0.02 AND reader(grouped)+grouped4096 - reader(tokens)+tokens4096 >= +0.02;
fixed-capacity replication: base grouped4096 - base tokens4096 >= +0.02. Video-bootstrap 95% CI."""
import os, sys, json, glob, random, copy, time
import numpy as np, torch, torch.nn.functional as F
sys.argv = [sys.argv[0]]
from memc3 import *
from peft import LoraConfig, get_peft_model
R = 'results/ucache'; folds = json.load(open('results/lab3_folds.json'))['folds']; SM = os.environ.get('SMOKE')
OUT = 'results/' + os.environ.get('OUTDIR', 'lvb_unified'); os.makedirs(OUT, exist_ok=True)
FOLDS = [int(x) for x in os.environ.get('FOLDS', '0,1').split(',')]
TEACH = {}
for f in glob.glob('results/lvb_seg/part*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q' and 'full KV' in x['res']: TEACH[x['uid']] = x['res']['full KV']
print('teacher answers', len(TEACH), flush=True)
TEMPLATE = None
def template():
    global TEMPLATE
    if TEMPLATE is None:
        ids = torch.tensor(proc.tokenizer.encode('hello', add_special_tokens=False), device=DEV)[None]
        with torch.no_grad(): TEMPLATE = lm(input_ids=ids, use_cache=True).past_key_values
    return TEMPLATE
def restore_cache(st):
    c = copy.deepcopy(template())
    for i, L in enumerate(c.layers):
        a, b = st[i]
        if i in FULL: L.keys, L.values = a.to(DEV), b.to(DEV)
        else: L.recurrent_states, L.conv_states = a.to(DEV), b.to(DEV)
    return c
def snap(c): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(c.layers)}
def back(c, st):
    for i, L in enumerate(c.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]].detach(); L.values = L.values[:, :, :st[i]].detach()
        else: L.recurrent_states, L.conv_states = st[i]
def mem(rec, kind, C, count=True):
    """first C entries (sorted by score) of a store, per layer (1, 4, m, 256) bf16 on GPU; counts read as copies"""
    if kind is None: return None
    s = rec[kind]; C = min(C, len(s['score'])); n = s['count'][:C].clamp(min=1) if count else torch.ones(C, dtype=torch.long)
    out = []
    for j in range(len(FULL)):
        K = s['K'][j][:, :C].to(DEV); V = s['V'][j][:, :C].to(DEV); nn_ = n.to(DEV)
        out.append((K.repeat_interleave(nn_, 1)[None].to(torch.bfloat16), V.repeat_interleave(nn_, 1)[None].to(torch.bfloat16)))
    return out
def logits(c, m, rec, q, grad):
    st = snap(c); n = set_mem(c, m) if m is not None else 0
    lg = answer({'post': rec['post']}, c, rec['mp'], q, grad=grad)[0][:4]
    for li in FULL:
        L = c.layers[li]; L.keys = L.keys[:, :, n:].detach(); L.values = L.values[:, :, n:].detach()
    back(c, st); return lg
LORA_RE = r'.*layers\.(3|7|11|15|19|23|27|31)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'
peft_lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_RE))
def set_active(on):
    if on: peft_lm.enable_adapter_layers()
    else: peft_lm.disable_adapter_layers()
LP = [p for n, p in peft_lm.named_parameters() if 'lora_' in n]; print('LoRA params', sum(p.numel() for p in LP), flush=True)
init_state = {n: p.detach().clone() for n, p in peft_lm.named_parameters() if 'lora_' in n}
def setw(stt):
    with torch.no_grad():
        for n, p in peft_lm.named_parameters():
            if 'lora_' in n: p.copy_(stt[n])
def load(v): return torch.load(f'{R}/{v}.pt', weights_only=False)
TRAIN_MEM = {'grouped': ('grp', 4096, True), 'tokens': ('tok', 4096, False)}
CONDS = [('base, window only', None, None, 0, True), ]
for C in [1024, 2048, 4096, 8192]:
    CONDS += [(f'base, most-used tokens {C}', None, 'tok', C, False), (f'base, grouped representatives + count {C}', None, 'grp', C, True)]
CONDS += [('base, grouped representatives without count 4096', None, 'grp', 4096, False),
          ('base, grouped representatives + count 4096 of another video', None, 'grp_other', 4096, True),
          ('reader trained on grouped, window only', 'grouped', None, 0, True),
          ('reader trained on grouped, grouped representatives + count 4096', 'grouped', 'grp', 4096, True),
          ('reader trained on grouped, grouped representatives + count 8192', 'grouped', 'grp', 8192, True),
          ('reader trained on grouped, most-used tokens 4096', 'grouped', 'tok', 4096, False),
          ('reader trained on grouped, grouped representatives + count 4096 of another video', 'grouped', 'grp_other', 4096, True),
          ('reader trained on tokens, most-used tokens 4096', 'tokens', 'tok', 4096, False),
          ('reader trained on tokens, grouped representatives + count 4096', 'tokens', 'grp', 4096, True)]
for fi in FOLDS:
    test = folds[fi]
    train = [v for v in sum(folds, []) if v not in test and os.path.exists(f'{R}/{v}.pt')]; test = [v for v in test if os.path.exists(f'{R}/{v}.pt')]
    random.Random(fi).shuffle(train); val = train[:5]; train = train[5:]
    if SM: val, train, test = val[:1], train[:2], test[:1]
    TRC = {v: load(v) for v in train + val}; print('fold', fi, 'train', len(train), 'val', len(val), 'test', len(test), flush=True)
    items = [(v, x) for v in train for x in TRC[v]['questions'] if x['uid'] in TEACH]; vitems = [(v, x) for v in val for x in TRC[v]['questions'] if x['uid'] in TEACH]
    states = {}
    for variant, (kind, C, cnt) in TRAIN_MEM.items():
        setw(init_state); set_active(True); opt = torch.optim.AdamW(LP, lr=1e-4, weight_decay=0.0); best, bst, step = -1, None, 0
        def val_acc():
            ok = []; cur_ = None
            with torch.no_grad():
                for v, x in vitems:
                    rec = TRC[v]
                    if cur_ != v: c = restore_cache(rec['cache']); m = mem(rec, kind, C, cnt); cur_ = v
                    ok.append('ABCD'[int(logits(c, m, rec, x['question'], False).argmax())] == x['answer'])
            return float(np.mean(ok))
        t0 = time.time()
        for ep in range(1 if SM else 4):
            rr = random.Random(ep); vs = sorted({v for v, _ in items}); rr.shuffle(vs); byq = {v: [x for vv, x in items if vv == v] for v in vs}
            for v in vs: rr.shuffle(byq[v])
            order = [(v, x) for v in vs for x in byq[v]]; cur = None
            for v, x in order:
                rec = TRC[v]
                if cur != v: c = restore_cache(rec['cache']); m = mem(rec, kind, C, cnt); cur = v
                lg = logits(c, m, rec, x['question'], True).float(); tl = torch.tensor(TEACH[x['uid']], device=DEV).float()
                loss = F.kl_div(lg.log_softmax(0), tl.log_softmax(0), log_target=True, reduction='sum') + 0.5 * F.cross_entropy(lg[None], torch.tensor(['ABCD'.index(x['answer'])], device=DEV))
                (loss / 8).backward(); step += 1
                if step % 8 == 0: torch.nn.utils.clip_grad_norm_(LP, 1.0); opt.step(); opt.zero_grad()
            va = val_acc(); print(f'  fold {fi} reader trained on {variant} epoch {ep} val acc {va:.3f} {time.time() - t0:.0f}s', flush=True)
            if va > best: best, bst = va, {n: p.detach().clone() for n, p in peft_lm.named_parameters() if 'lora_' in n}
        states[variant] = bst; opt.zero_grad(set_to_none=True)
    del TRC; torch.cuda.empty_cache()
    other = {v: test[(k + 1) % len(test)] for k, v in enumerate(test)}; RES = []
    with torch.no_grad():
        for v in test:
            rec = load(v); oth = load(other[v]); rec['grp_other'] = oth['grp']; del oth
            c = restore_cache(rec['cache']); M = {}
            for name, w, kind, C, cnt in CONDS:
                if (kind, C, cnt) not in M: M[(kind, C, cnt)] = mem(rec, kind, C, cnt)
            for x in rec['questions']:
                r = dict(uid=x['uid'], video=v, fold=fi, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x.get('qtype'), res={})
                for name, w, kind, C, cnt in CONDS:
                    if w is None: set_active(False)
                    else: set_active(True); setw(states[w])
                    r['res'][name] = logits(c, M[(kind, C, cnt)], rec, x['question'], False).float().log_softmax(0).cpu().numpy().round(4).tolist()
                if x['uid'] in TEACH: r['res']['full KV (teacher)'] = TEACH[x['uid']]
                r['n_entries'] = {f'{k}_{C}_{int(cnt)}': (0 if m is None else int(m[0][0].shape[2])) for (k, C, cnt), m in M.items()}
                RES.append(r)
            print('  eval', v, flush=True); del M, c, rec; torch.cuda.empty_cache()
    with open(f'{OUT}/' + ('smoke.jsonl' if SM else f'fold{fi}.jsonl'), 'w') as fo:
        for r in RES: fo.write(json.dumps(dict(r, kind='q')) + '\n')
print('ALL_DONE', flush=True)
