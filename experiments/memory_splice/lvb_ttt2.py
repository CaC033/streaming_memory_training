"""Question-answer TTT repair test. Diagnosis from lvb_ttt (301 q): store+own online LoRA 0.415 = store+other-video LoRA 0.412 < store 0.458; answer entropy
0.95 -> 0.33: generic damage, not content. Training was closed-book text with LoRA on full-attention q/k/v/o (the projections that read window/store).
Reuses results/ucache (window cache + carried DeltaNet state; store = most-used tokens, 8192 entries) so no re-streaming. Captions results/lvb_cap, self-QA
results/lvb_selfqa. Write variants (lr 1e-4, clip 1.0, r16, active only on question tokens):
  online, MLP + attention, letter targets (as lvb_ttt)        online, MLP only, letter targets
  online, MLP only, answer-text targets (question without options -> option text)    offline 2 epochs, MLP + attention, letter targets
Each variant: own LoRA and the previous video's LoRA of the same variant (other-video control). Pre-registered per variant:
no damage: store + other-video LoRA >= store - 0.01; content: own - other (with store) >= +0.03. Stop after two variants failing the content criterion."""
import os, sys, json, time, math, copy, argparse, re
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
UC = 'results/ucache'; vids = args.videos.split(':')
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
TEMPLATE = None
def restore_cache(st):
    global TEMPLATE
    if TEMPLATE is None:
        ids = torch.tensor(proc.tokenizer.encode('hello', add_special_tokens=False), device=DEV)[None]
        with torch.no_grad(): TEMPLATE = lm(input_ids=ids, use_cache=True).past_key_values
    c = copy.deepcopy(TEMPLATE)
    for i, L in enumerate(c.layers):
        a, b = st[i]
        if i in FULL: L.keys, L.values = a.to(DEV), b.to(DEV)
        else: L.recurrent_states, L.conv_states = a.to(DEV), b.to(DEV)
    return c
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
ON = [False]
def ask(S, cache, mem, mp, q, on):
    ON[0] = on; st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    with torch.no_grad(): lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); ON[0] = False; return lg
class LoRALin(torch.nn.Module):
    def __init__(s, base, r, kind, alpha=32):
        super().__init__(); s.base = base; s.sc = alpha / r; s.kind = kind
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
        m = LoRALin(getattr(layer.mlp, nm), args.rank, 'mlp'); setattr(layer.mlp, nm, m); LORA.append(m)
    if hasattr(layer, 'self_attn'):
        for nm in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            m = LoRALin(getattr(layer.self_attn, nm), args.rank, 'attn'); setattr(layer.self_attn, nm, m); LORA.append(m)
for p in model.parameters(): p.requires_grad_(False)
def lora_reset():
    g = torch.Generator(device=DEV).manual_seed(0)
    for m in LORA:
        m.A.data = torch.randn(m.A.shape, device=DEV, generator=g) / math.sqrt(m.A.shape[1]); m.B.data.zero_(); m.A.requires_grad_(True); m.B.requires_grad_(True)
def lora_get(): return [(m.A.detach().cpu().clone(), m.B.detach().cpu().clone()) for m in LORA]
def lora_set(st):
    for m, (a, b) in zip(LORA, st): m.A.data = a.to(DEV).clone(); m.B.data = b.to(DEV).clone()
def params(scope): return [q for m in LORA if scope == 'all' or m.kind == scope for q in (m.A, m.B)]
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def cap_texts(C): return [f'From {mmss(a)} to {mmss(b)}: {c}' for (a, b), c in zip(C['chunk_times'], C['captions'])]
def step(opt, P, ids, start):
    with torch.enable_grad():
        e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
        ON[0] = True; h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
        loss = F.cross_entropy(model.lm_head(h[0, start - 1:-1]).float(), ids[0, start:]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); ON[0] = False
    return float(loss)
def ntp(opt, P, text):
    ids = torch.tensor(proc.tokenizer.encode(text, add_special_tokens=False), device=DEV)[None]; return step(opt, P, ids, 1)
SUFFIX = "\nAnswer with the option's letter from the given choices directly."
def qa_ids(qtext, letter, target):
    if target == 'letter': user, ans = qtext + SUFFIX, letter
    else:
        lines = qtext.split('\n'); user = lines[0].replace('Question: ', '').strip(); ans = letter
        for l in lines[1:]:
            mm = re.match(r'^\(?([ABCD])[\)\.]\s*(.*)$', l.strip())
            if mm and mm.group(1) == letter: ans = mm.group(2).strip()
    pre = proc.tokenizer.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = proc.tokenizer.encode(pre, add_special_tokens=False); b = proc.tokenizer.encode(ans, add_special_tokens=False)
    return torch.tensor(a + b, device=DEV)[None], len(a)
def sft(opt, P, qtext, letter, target):
    ids, s = qa_ids(qtext, letter, target); return step(opt, P, ids, s)
def train(texts, qas, mode, scope, target):
    lora_reset(); P = params(scope); opt = torch.optim.AdamW(P, lr=args.lr, weight_decay=0.0); ls = []
    if mode == 'online':
        for t, qq in zip(texts, qas):
            ls.append(ntp(opt, P, t))
            for qt, L in qq:
                for _ in range(2): ls.append(sft(opt, P, qt, L, target))
    else:
        items = [('d', t) for t in texts] + [('q', x) for qq in qas for x in qq]
        for ep in range(2):
            for i in np.random.default_rng(ep).permutation(len(items)):
                k, x = items[i]; ls.append(ntp(opt, P, x) if k == 'd' else sft(opt, P, x[0], x[1], target))
    return ls
VARIANTS = [('online, MLP + attention, letter targets', 'online', 'all', 'letter'), ('online, MLP only, letter targets', 'online', 'mlp', 'letter'),
            ('online, MLP only, answer-text targets', 'online', 'mlp', 'text'), ('offline 2 epochs, MLP + attention, letter targets', 'offline', 'all', 'letter')]
donor = {}
for v in vids:
    if v in done: continue
    w0 = time.time()
    while not os.path.exists(f'{UC}/{v}.pt') and time.time() - w0 < 6 * 3600: time.sleep(60)
    time.sleep(30); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); t0 = time.time()
    cache = restore_cache(rec['cache']); S = {'post': rec['post']}; mp = rec['mp']
    s = rec['tok']; store = [(s['K'][j][None].to(DEV, torch.bfloat16), s['V'][j][None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    C = json.load(open(f'results/lvb_cap/{v}.json')); texts = cap_texts(C); QA = json.load(open(f'results/lvb_selfqa/{v}.json'))['qas']
    assert len(texts) == rec['chunks'] == len(QA), (len(texts), rec['chunks'], len(QA))
    R = {x['uid']: dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}) for x in rec['questions']}
    for x in rec['questions']:
        R[x['uid']]['res']['window only'] = ask(S, cache, None, mp, x['question'], False)
        R[x['uid']]['res']['window + store'] = ask(S, cache, store, mp, x['question'], False)
    info = {}
    for name, mode, scope, target in VARIANTS:
        t1 = time.time(); ls = train(texts, QA, mode, scope, target); own = lora_get(); info[name] = dict(loss_first=round(float(np.mean(ls[:20])), 3), loss_last=round(float(np.mean(ls[-20:])), 3), sec=round(time.time() - t1, 1))
        for x in rec['questions']:
            r = R[x['uid']]['res']; lora_set(own)
            r[f'window + store + own LoRA ({name})'] = ask(S, cache, store, mp, x['question'], True)
            r[f'window + own LoRA ({name})'] = ask(S, cache, None, mp, x['question'], True)
            if name in donor:
                lora_set(donor[name]); r[f'window + store + other-video LoRA ({name})'] = ask(S, cache, store, mp, x['question'], True)
        donor[name] = own
    for r in R.values(): fo.write(json.dumps(dict(r, kind='q', n_store=int(store[0][0].shape[2]))) + '\n')
    fo.write(json.dumps(dict(video=v, kind='video', chunks=rec['chunks'], train=info, sec=round(time.time() - t0, 1))) + '\n'); fo.flush()
    print(v, 'done %.0fs' % (time.time() - t0), info, flush=True)
    del cache, store, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
