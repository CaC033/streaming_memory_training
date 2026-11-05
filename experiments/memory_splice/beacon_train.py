"""Train beacon memory on NExT-QA splices (same 1200 training samples as options B/C). Student = 4K window + native state + trained beacons of
evicted chunks (read by the unchanged base model); teacher = full KV. Loss at the question: KL(teacher || student) over the option letters +
(1 - cosine) of the final hidden state. No answer labels. Trainable: beacon embeddings + LoRA used only in beacon forwards.
Checkpoints every 25 updates to results/beacon/ckpt.pt (resumable)."""
import os, sys, json, time, math, copy, random, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1200); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--contrast', action='store_true'); ap.add_argument('--margin', type=float, default=0.2); ap.add_argument('--lam', type=float, default=1.0)
ap.add_argument('--out', default='results/beacon'); args = ap.parse_args()
sys.argv = [sys.argv[0]]
from beacon_core import *
OUT = args.out; os.makedirs(OUT, exist_ok=True); W = args.window
ALL = json.load(open('data/splice_train.json'))
def post_len(x):
    i = [j for j, sg in enumerate(x['segments']) if sg['role'] == 'evidence'][0]; return sum(sg['end'] - sg['start'] for sg in x['segments'][i + 1:])
ALL = [x for x in ALL if post_len(x) <= 240]; random.Random(0).shuffle(ALL); ALL = ALL[:(6 if args.smoke else args.n)]
print('train samples', len(ALL), 'LoRA params', sum(p.numel() for p in LP), 'beacons', MB, flush=True)
class DS(torch.utils.data.Dataset):
    def __len__(s): return len(ALL)
    def __getitem__(s, i): return ALL[i], build_cpu(ALL[i])
opt = torch.optim.AdamW([{'params': LP, 'lr': 2e-4}, {'params': [BEMB], 'lr': 1e-3}], weight_decay=0.0)
nupd = math.ceil(len(ALL) / args.accum); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / 10) * max(0.1, 1 - u / max(1, nupd)))
start = 0; ck = f'{OUT}/ckpt.pt'
if os.path.exists(ck) and not args.smoke:
    st = torch.load(ck, weights_only=False); load_lora(st['lora']); BEMB.data.copy_(st['bemb'].to(DEV)); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['sample']
    print('resumed at sample', start, flush=True)
dl = torch.utils.data.DataLoader(torch.utils.data.Subset(DS(), list(range(start, len(ALL)))), batch_size=None, num_workers=6, collate_fn=lambda x: x, prefetch_factor=2)
log = open(f'{OUT}/train_log.jsonl', 'a'); t0 = time.time(); i = start
def stream(s, B):
    S = build_gpu(B); nC = len(S['spans']); P = S['P']; q = s['question']
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []; BK = {}; evicted = []
    for k in range(nC):
        a, b = S['spans'][k]; cA = fwd(S, a, b, cA, [k]); cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
        BK[k] = beacon_forward(cache, maxpos(S, k), grad=True)
        win.append((k, b - a)); keep = keep_recent(win, W)
        if len(keep) < len(win):
            ks = {x for x, _ in keep}; evicted += [kk for kk, _ in win if kk not in ks]; apply_keep(cache, win, keep, P); win = keep
    for kk in [kk for kk in BK if kk not in evicted]: BK.pop(kk)
    mp = maxpos(S, nC - 1)
    with torch.no_grad(): lt, ht = answer(S, cA, mp, q)
    del cA
    return dict(S=S, cache=cache, mp=mp, q=q, lt=lt, ht=ht, mem=catkv([BK[e] for e in evicted]), chunks=nC)
def KL(ls, lt): return F.kl_div(ls.float().log_softmax(0), lt.float().log_softmax(0), log_target=True, reduction='sum')
def step_opt():
    torch.nn.utils.clip_grad_norm_(LP + [BEMB], 1.0); opt.step(); opt.zero_grad(); sched.step()
    if (i // args.accum) % 25 == 0 or i >= len(ALL):
        torch.save(dict(lora=lora_state(), bemb=BEMB.detach().cpu(), opt=opt.state_dict(), sched=sched.state_dict(), sample=i), ck + '.tmp'); os.replace(ck + '.tmp', ck)
buf = []
for s, B in dl:
    if args.contrast:
        buf.append((s, B))
        if len(buf) < 2 and i + len(buf) < len(ALL): continue
        group = buf; buf = []
    else: group = [(s, B)]
    R = [stream(s_, B_) for s_, B_ in group]; loss = 0; recs = []
    for j, X in enumerate(R):
        ls, hs = ask(X['S'], X['cache'], X['mem'], X['mp'], X['q'], grad=True); ko = KL(ls, X['lt']); hc = 1 - F.cosine_similarity(hs.float(), X['ht'].float(), dim=0)
        l_ = ko + hc; rec = dict(kl=round(float(ko), 4), hid=round(float(hc), 4), n_mem=0 if X['mem'] is None else int(X['mem'][0][0].shape[2]), chunks=X['chunks'])
        if args.contrast and len(R) == 2:
            Y = R[1 - j]; lp, _ = ask(X['S'], X['cache'], Y['mem'], X['mp'], X['q'], grad=True); kp = KL(lp, X['lt'])
            l_ = l_ + args.lam * F.relu(args.margin + ko - kp); rec['kl_partner'] = round(float(kp), 4)
        loss = loss + l_; recs.append(rec)
    (loss / args.accum).backward()
    for rec in recs:
        i += 1; log.write(json.dumps(dict(i=i, **rec)) + '\n')
        if i % args.accum == 0 or i == len(ALL): step_opt()
    log.flush()
    if i % 20 < len(group) or args.smoke: print(f'sample {i} ' + ' '.join(f"{k} {v}" for k, v in recs[-1].items()) + f' {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB', flush=True)
    del R, loss; torch.cuda.empty_cache()
torch.save(dict(lora=lora_state(), bemb=BEMB.detach().cpu()), f'{OUT}/final{"_smoke" if args.smoke else ""}.pt'); print('ALL_DONE', flush=True)
