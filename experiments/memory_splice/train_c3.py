import os, sys, json, time, random, argparse, copy
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--out'); ap.add_argument('--samples', default='data/interrupt_train.json'); ap.add_argument('--n_train', type=int, default=1200); ap.add_argument('--max_post', type=int, default=240)
ap.add_argument('--window', type=int, default=4096); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--lr_scalar', type=float, default=1e-2); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--margin', type=float, default=0.1); ap.add_argument('--K', type=int, default=4); ap.add_argument('--w_rec', type=float, default=1.0); ap.add_argument('--no_rec', action='store_true')
ap.add_argument('--black_evidence', action='store_true'); ap.add_argument('--budget_min', type=float, default=140); ap.add_argument('--save_every', type=int, default=40); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--gradcheck', action='store_true')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); T0 = time.time(); torch.manual_seed(0)
from memc3 import *
writer = Writer3(K=args.K).to(DEV)
params = [p for p in writer.parameters() if p.requires_grad]; SC = writer.scalars(); MAT = [p for p in params if all(p is not x for x in SC)]
print('trainable', sum(p.numel() for p in params), flush=True)
opt = torch.optim.AdamW([dict(params=MAT, lr=args.lr, base=args.lr), dict(params=SC, lr=args.lr_scalar, base=args.lr_scalar)], weight_decay=0.0)
CK = os.path.join(args.out, 'ckpt.pt'); step = 0; hist = []
if os.path.exists(CK):
    st = torch.load(CK, map_location='cpu', weights_only=False); writer.load_state_dict(st['writer']); opt.load_state_dict(st['opt']); step = st['step']; hist = st['hist']; print('resumed at', step, flush=True)
def save(): torch.save(dict(writer=writer.state_dict(), opt=opt.state_dict(), step=step, hist=hist, args=vars(args), kind='writer3'), CK + '.tmp'); os.replace(CK + '.tmp', CK)
SM = [s for s in json.load(open(args.samples)) if s.get('post', 0) <= args.max_post]; random.Random(0).shuffle(SM); SM = SM[:args.n_train]
class DS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return build_cpu(self.items[i], args.black_evidence), self.items[i]
DL = torch.utils.data.DataLoader(DS(SM[step:]), batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=2)
GROUPS = dict(routing=[writer.logsig, writer.logalpha, writer.wage], key_value_proj=[writer.Wk, writer.Wv], readout=[writer.P, writer.up], vgate=[writer.vgate])
init = {k: float(getattr(writer, k)) for k in ['logsig', 'logalpha', 'wage']}
writer.train(); opt.zero_grad(set_to_none=True); t1 = time.time()
for B, s in DL:
    S = build_gpu(B); q = s['question']; y = torch.tensor([LETTERS.index(s['answer'])], device=DEV); stats, info = [], []
    cache, cA, bank, mem, win, c0, rl = stream3(S, writer, args.window, stats=stats, info=info, full=True, rec=not args.no_rec)
    mp = maxpos(S, len(S['spans']) - 1)
    lt, ht = answer(S, copy.deepcopy(cA), mp, q); del cA
    lc, _ = answer(S, copy.deepcopy(cache), mp, q)
    rec = dict(step=step + 1, items=len(bank['items']), merge=stats.count('merge'), new=stats.count('new'), replace=stats.count('replace'))
    if info:
        mins = [min(x['err']) for x in info]; ent = [-sum(p * np.log(p + 1e-12) for p in x['r']) for x in info]; wr = [sum(x['r'][:-1]) for x in info]
        rec.update(err_min=float(np.mean(mins)), err_min_sd=float(np.std(mins)), post_entropy=float(np.mean(ent)), written_to_existing=float(np.mean(wr)),
                   corr_err_written=float(np.corrcoef(mins, wr)[0, 1]) if len(mins) > 2 and np.std(mins) > 0 and np.std(wr) > 0 else float('nan'))
    if mem is not None:
        c1 = copy.deepcopy(cache); set_mem(c1, mem)
        ls, hs = answer(S, c1, mp, q, grad=True)
        ce = F.cross_entropy(ls[None], y); ce_clear = F.cross_entropy(lc[None], y)
        kl = (lt.log_softmax(0).exp() * (lt.log_softmax(0) - ls.log_softmax(0))).sum(); hid = 1 - F.cosine_similarity(hs, ht, dim=0)
        hinge = F.relu(args.margin - (ce_clear - ce)); lrec = torch.stack(rl).mean() if rl else torch.zeros((), device=DEV)
        loss = ce + kl + hid + hinge + args.w_rec * lrec
        (loss / args.accum).backward()
        rec.update(loss=float(loss), ce=float(ce), ce_clear=float(ce_clear), kl=float(kl), hid=float(hid), rec_loss=float(lrec), n_rec=len(rl), mem_ok=int(int(ls.argmax()) == int(y)))
        if args.gradcheck:
            rec['grad'] = {k: float(torch.sqrt(sum((p.grad ** 2).sum() for p in v if p.grad is not None))) for k, v in GROUPS.items()}
    step += 1
    if step % args.accum == 0:
        w = min(1.0, step / (args.accum * 10)); [g.__setitem__('lr', g['base'] * w) for g in opt.param_groups]
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    rec.update(sec=round(time.time() - t1, 1), logsig=float(writer.logsig), logalpha=float(writer.logalpha), wage=float(writer.wage), vgate=float(writer.vgate.mean())); t1 = time.time(); hist.append(rec)
    print(json.dumps(rec), flush=True)
    if step % args.save_every == 0 or (time.time() - T0) / 60 > args.budget_min:
        save()
        if (time.time() - T0) / 60 > args.budget_min: print('budget reached, saved at', step, flush=True); sys.exit(0)
save(); open(os.path.join(args.out, 'DONE'), 'w').write(str(step)); print('TRAIN_DONE', step, 'initial', init, flush=True)
