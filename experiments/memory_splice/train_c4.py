"""Train Writer4 with raw details present (bounded per-segment raw store) and a swap-contrast constraint:
loss = CE + KL(full-KV teacher || memory+raw) + hidden cosine + relu(m_raw - (CE_raw_only - CE)) + lam * relu(m_c + KL_own - KL_other_video_memory)."""
import os, sys, json, time, random, argparse, copy
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--out'); ap.add_argument('--samples', default='data/interrupt_train.json'); ap.add_argument('--n_train', type=int, default=800); ap.add_argument('--max_post', type=int, default=240)
ap.add_argument('--window', type=int, default=4096); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr_scalar', type=float, default=1e-2); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--m_raw', type=float, default=0.1); ap.add_argument('--m_c', type=float, default=0.2); ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--raw_cap', type=int, default=512)
ap.add_argument('--budget_min', type=float, default=400); ap.add_argument('--save_every', type=int, default=20); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--K', type=int, default=4); ap.add_argument('--m', type=int, default=16); ap.add_argument('--route', default='cosine'); ap.add_argument('--merge', default='exact'); ap.add_argument('--span', type=int, default=2)
ap.add_argument('--init', default='runs/r_cosine/ckpt.pt'); ap.add_argument('--drop_ev', type=float, default=0.0); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); T0 = time.time(); torch.manual_seed(0); random.seed(0)
from memc4 import *
writer = Writer4(m=args.m, K=args.K, route=args.route, merge=args.merge, span=args.span).to(DEV)
if args.init: print('init', load_tiled(writer, torch.load(args.init, map_location='cpu', weights_only=False)['writer']), flush=True)
params = [p for p in writer.parameters() if p.requires_grad]; SC = [p for p in writer.scalars() if p.requires_grad]; MAT = [p for p in params if all(p is not x for x in SC)]
print('trainable', sum(p.numel() for p in params), flush=True)
opt = torch.optim.AdamW([dict(params=MAT, lr=args.lr, base=args.lr), dict(params=SC, lr=args.lr_scalar, base=args.lr_scalar)], weight_decay=0.0)
CK = os.path.join(args.out, 'ckpt.pt'); step = 0; hist = []
if os.path.exists(CK):
    st = torch.load(CK, map_location='cpu', weights_only=False); writer.load_state_dict(st['writer']); opt.load_state_dict(st['opt']); step = st['step']; hist = st['hist']
    print('resumed at sample', step, flush=True)
def save(): torch.save(dict(writer=writer.state_dict(), opt=opt.state_dict(), step=step, hist=hist, args=vars(args)), CK + '.tmp'); os.replace(CK + '.tmp', CK)
SM = [s for s in json.load(open(args.samples)) if s.get('post', 0) <= args.max_post]; random.Random(0).shuffle(SM); SM = SM[:args.smoke or args.n_train]
class DS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return build_cpu(self.items[i]), self.items[i]
DL = torch.utils.data.DataLoader(DS(SM[step:]), batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=2)
kl_of = lambda lt, ls: (lt.log_softmax(0).exp() * (lt.log_softmax(0) - ls.log_softmax(0))).sum()
writer.train(); opt.zero_grad(set_to_none=True); t1 = time.time(); prev_items = None
for B, s in DL:
    S = build_gpu(B); q = s['question']; y = torch.tensor([LETTERS.index(s['answer'])], device=DEV); stats = []; seed_of(s['qid'])
    stores = dict(raw=RawStore(args.raw_cap, 'seg'))
    cache, cA, bank, mem = stream4(S, writer, args.window, stores, stats=stats, full=True)
    mp = maxpos(S, len(S['spans']) - 1); dropped = int(random.random() < args.drop_ev)
    EVA = all_ev_chunks(s); raw = stores['raw'].kv_without(EVA) if dropped else stores['raw'].kv()
    def ans(m_, grad=False):
        c1 = copy.deepcopy(cache); set_mem(c1, m_); return answer(S, c1, mp, q, grad=grad)
    with torch.no_grad():
        lt, ht = answer(S, copy.deepcopy(cA), mp, q); del cA
        lr_, _ = ans(raw)
    rec = dict(step=step + 1, items=len(bank['items']), merge=stats.count('merge'), new=stats.count('new'), pair=stats.count('pair-merge'),
               dropped=dropped, ev_raw=stores['raw'].n_from(EVA), teacher_ok=int(int(lt.argmax()) == int(y)), raw_ok=int(int(lr_.argmax()) == int(y)), nraw=0 if raw is None else int(raw[0][0].shape[2]))
    if mem is not None:
        ls, hs = ans(catkv([mem, raw]), grad=True)
        ce = F.cross_entropy(ls[None], y); ce_raw = F.cross_entropy(lr_[None], y); kl = kl_of(lt, ls); hid = 1 - F.cosine_similarity(hs, ht, dim=0)
        h_raw = F.relu(args.m_raw - (ce_raw - ce)); h_c = torch.zeros((), device=DEV); kl_o = None
        if prev_items:
            with torch.no_grad():
                pm = kv_with_pos(writer, prev_items, [it['pos'] for it in bank['items']]); lo, _ = ans(catkv([pm, raw])); kl_o = kl_of(lt, lo)
            h_c = F.relu(args.m_c + kl - kl_o)
        loss = ce + kl + hid + h_raw + args.lam * h_c
        (loss / args.accum).backward()
        rec.update(loss=float(loss), ce=float(ce), ce_raw=float(ce_raw), kl=float(kl), kl_other=None if kl_o is None else float(kl_o), hid=float(hid),
                   h_raw=float(h_raw), h_c=float(h_c), mem_ok=int(int(ls.argmax()) == int(y)), kl_raw=float(kl_of(lt, lr_)))
        prev_items = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]; del bank
    step += 1
    if step % args.accum == 0:
        w = min(1.0, step / (args.accum * 5)); [g.__setitem__('lr', g['base'] * w) for g in opt.param_groups]
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    rec['sec'] = round(time.time() - t1, 1); rec['b_old'] = float(writer.b_old); rec['vgate'] = float(writer.vgate.mean()); t1 = time.time(); hist.append(rec)
    if step % 10 == 0 or step <= 3 or args.smoke:
        h = [x for x in hist[-50:] if 'ce' in x]; ho = [x for x in h if x['kl_other'] is not None]
        hd = [x for x in hist[-100:] if 'ce' in x and x.get('dropped')]
        if hd: print('   evidence details dropped (last 100, n=%d): kl own %.3f other %.3f raw-only %.3f' % (len(hd), np.mean([x['kl'] for x in hd]), np.mean([x['kl_other'] for x in hd if x['kl_other'] is not None] or [np.nan]), np.mean([x['kl_raw'] for x in hd])), flush=True)
        print('sample', step, '| ce %.3f raw %.3f | kl own %.3f other %.3f raw-only %.3f | acc mem+raw %.2f raw %.2f teacher %.2f | items %.1f merge %.1f pair %.1f | nraw %.0f b_old %.3f vgate %.3f | sec %.1f gpu %.1fGB' % (
            np.mean([x['ce'] for x in h]), np.mean([x['ce_raw'] for x in h]), np.mean([x['kl'] for x in h]), np.mean([x['kl_other'] for x in ho]) if ho else float('nan'),
            np.mean([x['kl_raw'] for x in h]), np.mean([x['mem_ok'] for x in h]), np.mean([x['raw_ok'] for x in h]), np.mean([x['teacher_ok'] for x in h]),
            np.mean([x['items'] for x in h]), np.mean([x['merge'] for x in h]), np.mean([x['pair'] for x in h]), np.mean([x['nraw'] for x in h]),
            rec['b_old'], rec['vgate'], np.mean([x['sec'] for x in hist[-10:]]), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if step % args.save_every == 0 or (time.time() - T0) / 60 > args.budget_min:
        save()
        if (time.time() - T0) / 60 > args.budget_min: print('budget reached, saved at', step, flush=True); sys.exit(0)
save(); open(os.path.join(args.out, 'DONE'), 'w').write(str(step)); print('TRAIN_DONE', step, flush=True)
