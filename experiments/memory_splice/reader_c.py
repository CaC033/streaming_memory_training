"""Trained reader for general memory + details on interrupted splices (fixed total 576 tokens).
Two LoRA readers (r=16 on q/k/v/o of the 8 full-attention layers, active only while the question is read; the video stream, the writer and
the stored KV are computed with the adapters off):
  'raw' reader trained on raw 576 only; 'mem' reader trained on general memory (QA-only writer c6_time, 4 units x 16) + raw 512.
Both see the same samples with evidence-detail dropout 0.5. Loss = KL(full-KV teacher || reader) + 0.5 CE.
--phase train: interrupt_train (post <= 240), question at the end of the stream. --phase eval: interrupt_test, questions 120/240/480 s after evidence."""
import os, sys, json, time, math, copy, random, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--phase'); ap.add_argument('--out'); ap.add_argument('--n_train', type=int, default=1600); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--accum', type=int, default=8); ap.add_argument('--budget_min', type=float, default=220); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=5)
ap.add_argument('--ckpt', default='runs/reader_c/lora.pt'); ap.add_argument('--writer', default='runs/c6_time/ckpt.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]; T0 = time.time(); random.seed(0); torch.manual_seed(0)
from memc4 import *
from memc4 import _att
from peft import LoraConfig, get_peft_model
W = 4096; CH = 16; B = 576; m, K = 16, 4; CAPR = B - m * K
st = torch.load(args.writer, map_location='cpu', weights_only=False); writer = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV)
print('writer', writer.load_state_dict(st['writer'], strict=False), flush=True); writer.eval()
for p in writer.parameters(): p.requires_grad_(False)
LORA_RE = r'.*layers\.(3|7|11|15|19|23|27|31)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)'
cfg = lambda: LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_RE)
peft_lm = get_peft_model(lm, cfg(), adapter_name='raw'); peft_lm.add_adapter('mem', cfg())
LP = {a: [p for n, p in peft_lm.named_parameters() if f'.{a}.' in n and 'lora_' in n] for a in ['raw', 'mem']}
for a in LP:
    for p in LP[a]: p.requires_grad_(True)
def lora_off(): peft_lm.base_model.disable_adapter_layers()
def lora_on(): peft_lm.base_model.enable_adapter_layers()
lora_off()
print('LoRA params per reader', {a: sum(p.numel() for p in v) for a, v in LP.items()}, flush=True)
def stream(S, asks, on_ask):
    """Base-model stream (adapters off). Raw stores of 576 and 512 (per-chunk quota, later-use), writer updated on evicted chunks."""
    P = S['P']; nC = len(S['spans']); rawB = RawStore(B, 'chunk'); rawC = RawStore(CAPR, 'chunk'); bank = dict(items=[])
    lora_off()
    with torch.no_grad():
        cache = fwd(S, 0, P, None); cA = copy.deepcopy(cache); win = []; use = {}; Hs = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k]); CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']; Hs[k] = H
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv in pend:
                    writer.write(bank, Hs.pop(kk), maxpos(S, kk), k); bank.pop('relabel', None); rawB.add(Kr, Vr, sv, kk, kk); rawC.add(Kr, Vr, sv, kk, kk)
            if k in asks:
                mem = writer.kv(bank)
                with torch.enable_grad(): on_ask(k, cache, cA, mem, rawB, rawC, bank)
                lora_off()
    return bank
def logits(S, cache, mp, q, mem, adapter, grad=False):
    c1 = copy.deepcopy(cache); set_mem(c1, mem)
    if adapter is None:
        lora_off(); return answer(S, c1, mp, q, grad=grad)[0]
    lora_on(); peft_lm.set_adapter(adapter)
    for a in LP:
        for p in LP[a]: p.requires_grad_(a == adapter and grad)
    return answer(S, c1, mp, q, grad=grad)[0]
if args.phase == 'train':
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    SM = [s for s in json.load(open('data/interrupt_train.json')) if s.get('post', 0) <= 240]; random.Random(1).shuffle(SM); SM = SM[:args.n_train]
    opt = {a: torch.optim.AdamW(LP[a], lr=args.lr, weight_decay=0.0) for a in LP}; step = 0; hist = []
    if os.path.exists(args.ckpt):
        sd = torch.load(args.ckpt, map_location='cpu', weights_only=False); step = sd['step']; hist = sd['hist']
        with torch.no_grad():
            for n, p in peft_lm.named_parameters():
                if n in sd['lora']: p.copy_(sd['lora'][n])
        for a in opt: opt[a].load_state_dict(sd['opt'][a])
        print('resumed at', step, flush=True)
    def save():
        sd = dict(lora={n: p.detach().cpu() for n, p in peft_lm.named_parameters() if 'lora_' in n}, opt={a: o.state_dict() for a, o in opt.items()}, step=step, hist=hist)
        torch.save(sd, args.ckpt + '.tmp'); os.replace(args.ckpt + '.tmp', args.ckpt)
    for s in SM[step:]:
        S = build_gpu(build_cpu(s)); nC = len(S['spans']); y = torch.tensor([LETTERS.index(s['answer'])], device=DEV); seed_of(s['qid']); EVA = all_ev_chunks(s)
        drop = random.random() < 0.5; rec = dict(step=step, drop=int(drop))
        def on_ask(k, cache, cA, mem, rawB, rawC, bank):
            mp = maxpos(S, k)
            with torch.no_grad(): lt = logits(S, cA, mp, s['question'], None, None)
            rB = rawB.kv_without(EVA) if drop else rawB.kv(); rC = rawC.kv_without(EVA) if drop else rawC.kv()
            for a, inp in [('raw', rB), ('mem', catkv([mem, rC]))]:
                ls = logits(S, cache, mp, s['question'], inp, a, grad=True)
                loss = F.kl_div(ls.log_softmax(0), lt.log_softmax(0), log_target=True, reduction='sum') + 0.5 * F.cross_entropy(ls[None], y)
                (loss / args.accum).backward(); rec[f'loss {a}'] = float(loss); rec[f'ok {a}'] = int(int(ls.argmax()) == int(y))
            rec['ok teacher'] = int(int(lt.argmax()) == int(y))
        stream(S, {nC - 1}, on_ask); step += 1; hist.append(rec)
        if step % args.accum == 0:
            for a in opt: torch.nn.utils.clip_grad_norm_(LP[a], 1.0); opt[a].step(); opt[a].zero_grad(set_to_none=True)
        if step % 20 == 0:
            h = hist[-100:]; print('sample', step, ' | '.join(f'{k} {np.mean([x[k] for x in h]):.3f}' for k in ['loss raw', 'loss mem', 'ok raw', 'ok mem', 'ok teacher']), f'| {time.time() - T0:.0f}s', flush=True)
        if step % 40 == 0: save()
        del S; torch.cuda.empty_cache()
        if (time.time() - T0) / 60 > args.budget_min: save(); print('budget reached at', step, flush=True); sys.exit(0)
    save(); open(os.path.join(os.path.dirname(args.ckpt), 'DONE'), 'w').write(str(step)); print('TRAIN_DONE', step, flush=True)
else:
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    with torch.no_grad():
        for n, p in peft_lm.named_parameters():
            if n in sd['lora']: p.copy_(sd['lora'][n])
    print('loaded readers trained on', sd['step'], 'samples', flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True); ALL = json.load(open('data/interrupt_test.json')); samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
    done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a'); prev = None
    for s in samples:
        if s['qid'] in done: continue
        t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); EVC = all_ev_chunks(s); asks = {}
        for d in [120, 240, 480]:
            k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
            if k < nC: asks.setdefault(k, []).append(d)
        rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={})
        def on_ask(k, cache, cA, mem, rawB, rawC, bank):
            mp = maxpos(S, k); lora_off()
            with torch.no_grad():
                other = catkv([kv_with_pos(writer, prev, [it['pos'] for it in bank['items']]), None]) if prev else None
                for d in asks[k]:
                    r = rec['res'].setdefault(str(d), {}); L = lambda inp, a: logits(S, cache, mp, q, inp, a).log_softmax(0).cpu().numpy().round(4).tolist()
                    for suf, rB, rC in [('', rawB.kv(), rawC.kv()), (' without evidence details', rawB.kv_without(EVC), rawC.kv_without(EVC))]:
                        for a, an in [(None, 'base model'), ('raw', 'reader trained on details'), ('mem', 'reader trained on memory + details')]:
                            r[f'{an}: raw {B}{suf}'] = L(rB, a); r[f'{an}: memory + raw {CAPR}{suf}'] = L(catkv([mem, rC]), a); r[f'{an}: raw {CAPR}{suf}'] = L(rC, a)
                        if prev: r[f'reader trained on memory + details: other video memory + raw {CAPR}{suf}'] = L(catkv([other, rC]), 'mem')
                    for a, an in [(None, 'base model'), ('raw', 'reader trained on details'), ('mem', 'reader trained on memory + details')]:
                        r[f'{an}: window only'] = L(None, a); r[f'{an}: memory only'] = L(mem, a)
        bank = stream(S, set(asks), on_ask); prev = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]
        rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
        del S; torch.cuda.empty_cache()
    print('ALL_DONE', flush=True)
