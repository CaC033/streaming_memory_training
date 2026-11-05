
import os, sys, json, time, random, argparse, copy
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--out'); ap.add_argument('--samples', default='data/splice_train.json'); ap.add_argument('--n_train', type=int, default=1200); ap.add_argument('--max_post', type=int, default=240)
ap.add_argument('--window', type=int, default=4096); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--lr_scalar', type=float, default=1e-2); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--margin', type=float, default=0.1)
ap.add_argument('--black_evidence', action='store_true'); ap.add_argument('--budget_min', type=float, default=50); ap.add_argument('--save_every', type=int, default=40); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--m', type=int, default=16); ap.add_argument('--K', type=int, default=16); ap.add_argument('--route', default='v1')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); T0 = time.time(); torch.manual_seed(0)
from memc import *
writer = (Writer(m=args.m, K=args.K) if args.route == 'v1' else Writer2(m=args.m, K=args.K, route=args.route)).to(DEV)
params = [p for p in writer.parameters() if p.requires_grad]; print('trainable', sum(p.numel() for p in params), flush=True)
SC = [p for p in (writer.scalars() if hasattr(writer, 'scalars') else [writer.vgate, writer.tau, writer.bnew]) if p.requires_grad]; MAT = [p for p in params if all(p is not x for x in SC)]
opt = torch.optim.AdamW([dict(params=MAT, lr=args.lr, base=args.lr), dict(params=SC, lr=args.lr_scalar, base=args.lr_scalar)], weight_decay=0.0)
CK = os.path.join(args.out, 'ckpt.pt'); step = 0; hist = []
if os.path.exists(CK):
    st = torch.load(CK, map_location='cpu', weights_only=False); writer.load_state_dict(st['writer']); opt.load_state_dict(st['opt']); step = st['step']; hist = st['hist']
    print('resumed at sample', step, flush=True)
def save(): torch.save(dict(writer=writer.state_dict(), opt=opt.state_dict(), step=step, hist=hist, args=vars(args)), CK + '.tmp'); os.replace(CK + '.tmp', CK)
SM = [s for s in json.load(open(args.samples)) if s.get('post', 0) <= args.max_post]; random.Random(0).shuffle(SM); SM = SM[:args.n_train]
class DS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return build_cpu(self.items[i], args.black_evidence), self.items[i]
DL = torch.utils.data.DataLoader(DS(SM[step:]), batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=2)
writer.train(); opt.zero_grad(set_to_none=True); t1 = time.time()
for B, s in DL:
    S = build_gpu(B); q = s['question']; y = torch.tensor([LETTERS.index(s['answer'])], device=DEV); stats = []
    cache, cA, bank, mem, win, c0 = stream(S, writer, args.window, stats=stats, full=True)
    mp = maxpos(S, len(S['spans']) - 1)
    lt, ht = answer(S, copy.deepcopy(cA), mp, q); del cA
    lc, _ = answer(S, copy.deepcopy(cache), mp, q)
    rec = dict(step=step + 1, items=len(bank['items']), merge=stats.count('merge'), new=stats.count('new'), replace=stats.count('replace'), skip=stats.count('skip'),
               teacher_ok=int(int(lt.argmax()) == int(y)), clear_ok=int(int(lc.argmax()) == int(y)))
    if mem is not None:
        c1 = copy.deepcopy(cache); set_mem(c1, mem)
        ls, hs = answer(S, c1, mp, q, grad=True)
        ce = F.cross_entropy(ls[None], y); ce_clear = F.cross_entropy(lc[None], y)
        kl = (lt.log_softmax(0).exp() * (lt.log_softmax(0) - ls.log_softmax(0))).sum()
        hid = 1 - F.cosine_similarity(hs, ht, dim=0)
        hinge = F.relu(args.margin - (ce_clear - ce))
        loss = ce + kl + hid + hinge
        (loss / args.accum).backward()
        rec.update(loss=float(loss), ce=float(ce), ce_clear=float(ce_clear), kl=float(kl), hid=float(hid), hinge=float(hinge), mem_ok=int(int(ls.argmax()) == int(y)))
    step += 1
    if step % args.accum == 0:
        w = min(1.0, step / (args.accum * 10)); [g.__setitem__('lr', g['base'] * w) for g in opt.param_groups]
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    rec['sec'] = round(time.time() - t1, 1); rec['vgate'] = float(writer.vgate.mean()); t1 = time.time(); hist.append(rec)
    if step % 10 == 0 or step <= 3:
        h = [x for x in hist[-50:] if 'ce' in x]
        print('sample', step, 'ce %.3f clear %.3f kl %.3f hid %.3f | acc mem %.2f clear %.2f teacher %.2f | items %.1f merge %.1f new %.1f repl %.1f skip %.1f | vgate %.4f tau %.2f bnew %.2f | sec %.1f mem %.1fGB' % (
            np.mean([x['ce'] for x in h]), np.mean([x['ce_clear'] for x in h]), np.mean([x['kl'] for x in h]), np.mean([x['hid'] for x in h]),
            np.mean([x['mem_ok'] for x in h]), np.mean([x['clear_ok'] for x in h]), np.mean([x['teacher_ok'] for x in h]),
            np.mean([x['items'] for x in h]), np.mean([x['merge'] for x in h]), np.mean([x['new'] for x in h]), np.mean([x['replace'] for x in h]), np.mean([x.get('skip', 0) for x in h]),
            rec['vgate'], float(writer.tau), float(writer.bnew), np.mean([x['sec'] for x in hist[-10:]]), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if step % args.save_every == 0 or (time.time() - T0) / 60 > args.budget_min:
        save()
        if (time.time() - T0) / 60 > args.budget_min: print('budget reached, saved at', step, flush=True); sys.exit(0)
save(); open(os.path.join(args.out, 'DONE'), 'w').write(str(step)); print('TRAIN_DONE', step, flush=True)
