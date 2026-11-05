"""Route 2 pilot: train the model to read merged tokens.
MAIN (per user): a separate gated branch per full-attention layer reads the merged tokens with its own softmax; the original attention over
window + raw KV is untouched; branch output * tanh(gate) (gate zero-initialised) is added before o_proj. Trained: gates + low-rank query/key
adapters (zero-init). COMPARISON: LoRA (r=16) on q/k/v/o of the 8 full-attention layers, active only while the
question is processed (video tokens were encoded by the frozen model and are fixed in the cache). Loss: KL to the full-KV teacher's A-D
distribution (results/lvb_seg 'full KV') + 0.5 CE. Two folds by video; per fold two readers: trained with raw 4096 only, and with raw 4096 +
merged tokens. Evaluation on the other fold, including the base model, merged-only, and merged tokens of another video."""
import os, sys, json, glob, math, random, copy, time, csv
import numpy as np, torch, torch.nn.functional as F
sys.argv = [sys.argv[0]]
from memc3 import *
from peft import LoraConfig, get_peft_model
R = 'results/rcache'; folds = json.load(open('results/lab3_folds.json'))['folds']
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
def gpu(m): return None if m is None else [(K.to(DEV), V.to(DEV)) for K, V in m]
def cat(a, b):
    if a is None: return b
    if b is None: return a
    return [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(a, b)]
def logits(c, mem, rec, q, grad):
    st = snap(c); n = set_mem(c, mem) if mem is not None else 0
    lg = answer({'post': rec['post']}, c, rec['mp'], q, grad=grad)[0][:4]
    for li in FULL:
        L = c.layers[li]; L.keys = L.keys[:, :, n:].detach(); L.values = L.values[:, :, n:].detach()
    back(c, st); return lg
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
BR = {'mem': None, 'on': False}
class Branch(nn.Module):
    def __init__(s, nl=8, nh=16, d=256, r=16):
        super().__init__(); s.gate = nn.Parameter(torch.zeros(nl, nh)); s.qa = nn.Parameter(torch.randn(nl, d, r) * 0.01); s.qb = nn.Parameter(torch.zeros(nl, r, d))
        s.ka = nn.Parameter(torch.randn(nl, d, r) * 0.01); s.kb = nn.Parameter(torch.zeros(nl, r, d)); s.lt = nn.Parameter(torch.zeros(nl))
    def forward(s, i, q, K, V):          # q (b, nh, nq, d) post-RoPE; K, V (1, nkv, m, d)
        q = q.float(); K = K.float(); V = V.float()
        q = q + (q @ s.qa[i]) @ s.qb[i]; K = K + (K @ s.ka[i]) @ s.kb[i]
        rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
        a = torch.softmax((q @ K.transpose(-1, -2)) / 16.0 * s.lt[i].exp(), -1); o = a @ V                 # (b, nh, nq, d)
        return o * torch.tanh(s.gate[i]).view(1, -1, 1, 1)
BRANCH = Branch().to(DEV); BR_INIT = {k: v.detach().clone() for k, v in BRANCH.state_dict().items()}
LI = {li: i for i, li in enumerate(FULL)}
_orig_attn = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_with_branch(module, query, key, value, attention_mask, **kw):
    out, w = _orig_attn(module, query, key, value, attention_mask, **kw)       # out (b, nq, nh, d)
    if BR['on'] and BR['mem'] is not None and module.layer_idx in LI:
        i = LI[module.layer_idx]; Km, Vm = BR['mem'][i]
        out = out + BRANCH(i, query, Km, Vm).transpose(1, 2).to(out.dtype)
    return out, w
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_with_branch
LORA_RE = r'.*layers\.(3|7|11|15|19|23|27|31)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'
def new_reader():
    global lm
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_RE)
    return cfg
base_lm = lm
peft_lm = get_peft_model(base_lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_RE))
import memc as _memc
def set_active(on):
    if on: peft_lm.enable_adapter_layers()
    else: peft_lm.disable_adapter_layers()
LP = [p for n, p in peft_lm.named_parameters() if 'lora_' in n]; print('LoRA params', sum(p.numel() for p in LP), flush=True)
init_state = {n: p.detach().clone() for n, p in peft_lm.named_parameters() if 'lora_' in n}
def reset_lora():
    with torch.no_grad():
        for n, p in peft_lm.named_parameters():
            if 'lora_' in n: p.copy_(init_state[n])
def load(v): return torch.load(f'{R}/{v}.pt', weights_only=False)
rows = []; RES = []
for fi, test in enumerate(folds[:1] if os.environ.get('SMOKE') else folds):
    train = [v for v in sum(folds, []) if v not in test and os.path.exists(f'{R}/{v}.pt')]; test = [v for v in test if os.path.exists(f'{R}/{v}.pt')]
    random.Random(fi).shuffle(train); val = train[:5]; train = train[5:]
    if os.environ.get('SMOKE'): val, train, test = val[:1], train[:2], test[:1]
    TRC = {v: load(v) for v in train + val}; print('fold', fi, 'train', len(train), 'val', len(val), 'test', len(test), flush=True)
    items = [(v, x) for v in train for x in TRC[v]['questions'] if x['uid'] in TEACH]; vitems = [(v, x) for v in val for x in TRC[v]['questions'] if x['uid'] in TEACH]
    states = {}
    BR0 = BR_INIT
    for variant in ['branch', 'raw+merged']:
        if variant == 'branch':
            BRANCH.load_state_dict(BR0); set_active(False); params = list(BRANCH.parameters()); opt = torch.optim.AdamW(params, lr=float(os.environ.get('BR_LR', '1e-3')), weight_decay=0.0)
        else:
            reset_lora(); set_active(True); params = LP; opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        best, bad, bst = -1, 0, None; step = 0
        def memof(rec):
            if variant == 'branch': BR['on'] = True; BR['mem'] = gpu(rec['coarse']); return gpu(rec['raw'])
            BR['on'] = False; return cat(gpu(rec['raw']), gpu(rec['coarse']))
        def val_acc():
            ok = []
            with torch.no_grad():
                cur_ = None
                for v, x in vitems:
                    rec = TRC[v]
                    if cur_ != v: c = restore_cache(rec['cache']); cur_ = v
                    lg = logits(c, memof(rec), rec, x['question'], False); ok.append('ABCD'[int(lg.argmax())] == x['answer'])
            return float(np.mean(ok))
        t0 = time.time()
        for ep in range(1 if os.environ.get('SMOKE') else (int(os.environ.get('BR_EP', '4')) if variant == 'branch' else 4)):
            rr = random.Random(ep); vs = sorted({v for v, _ in items}); rr.shuffle(vs); byq = {v: [x for vv, x in items if vv == v] for v in vs}
            for v in vs: rr.shuffle(byq[v])
            order = [(v, x) for v in vs for x in byq[v]]; cur = None
            for j, (v, x) in enumerate(order):
                rec = TRC[v]
                if cur != v: c = restore_cache(rec['cache']); cur = v; mem = memof(rec)
                lg = logits(c, mem, rec, x['question'], True).float(); tl = torch.tensor(TEACH[x['uid']], device=DEV).float()
                loss = F.kl_div(lg.log_softmax(0), tl.log_softmax(0), log_target=True, reduction='sum') + 0.5 * F.cross_entropy(lg[None], torch.tensor(['ABCD'.index(x['answer'])], device=DEV))
                (loss / 8).backward(); step += 1
                if step % 8 == 0: torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            va = val_acc(); print(f'  fold {fi} {variant} epoch {ep} val acc {va:.3f} {time.time() - t0:.0f}s', flush=True)
            if va > best: best, bst = va, ({k: x.detach().clone() for k, x in BRANCH.state_dict().items()} if variant == 'branch' else {n: p.detach().clone() for n, p in peft_lm.named_parameters() if 'lora_' in n})
            print(f'    gates mean |tanh| {float(torch.tanh(BRANCH.gate).abs().mean()):.4f}', flush=True) if variant == 'branch' else None
        states[variant] = bst; BR['on'] = False
    del TRC; torch.cuda.empty_cache()
    TE = {v: load(v) for v in test}; other = {v: test[(k + 1) % len(test)] for k, v in enumerate(test)}
    BRANCH.load_state_dict(states['branch'])
    def setw(stt):
        with torch.no_grad():
            for n, p in peft_lm.named_parameters():
                if 'lora_' in n: p.copy_(stt[n])
    conds = [('base model, window only', None, 'none', None), ('base model, raw 4096', None, 'raw', None), ('base model, raw 4096 + merged in the same attention', None, 'raw+merged', None),
             ('separate branch: raw 4096 + merged', None, 'raw', 'own'), ('separate branch: raw 4096 + merged of another video', None, 'raw', 'other'),
             ('separate branch: merged only (no raw)', None, 'none', 'own'),
             ('LoRA reader, merged in the same attention: raw 4096 + merged', 'raw+merged', 'raw+merged', None), ('LoRA reader, merged in the same attention: raw 4096 only', 'raw+merged', 'raw', None),
             ('LoRA reader, merged in the same attention: window only', 'raw+merged', 'none', None)]
    with torch.no_grad():
        for v in test:
            rec = TE[v]; c = restore_cache(rec['cache']); oth = TE[other[v]]
            M = {'none': None, 'raw': gpu(rec['raw']), 'raw+merged': cat(gpu(rec['raw']), gpu(rec['coarse'])), 'raw+other': cat(gpu(rec['raw']), gpu(oth['coarse'])), 'merged': gpu(rec['coarse'])}
            for x in rec['questions']:
                r = dict(uid=x['uid'], video=v, fold=fi, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], res={})
                for name, w, mk, br in conds:
                    if w is None: set_active(False)
                    else: set_active(True); setw(states[w])
                    BR['on'] = br is not None; BR['mem'] = gpu(rec['coarse']) if br == 'own' else (gpu(oth['coarse']) if br == 'other' else None)
                    r['res'][name] = logits(c, M[mk], rec, x['question'], False).float().log_softmax(0).cpu().numpy().round(4).tolist()
                if x['uid'] in TEACH: r['res']['full KV (teacher)'] = TEACH[x['uid']]
                RES.append(r)
            print('  eval', v, flush=True)
    del TE; torch.cuda.empty_cache()
os.makedirs('results/' + os.environ.get('OUTDIR', 'lvb_reader'), exist_ok=True)
with open('results/' + os.environ.get('OUTDIR', 'lvb_reader') + '/' + ('smoke.jsonl' if os.environ.get('SMOKE') else 'part0.jsonl'), 'w') as fo:
    for r in RES: fo.write(json.dumps(dict(r, kind='q')) + '\n')
print('ALL_DONE', flush=True)
