"""Joint reconstruction variant: each unit is trained so that the unit TOGETHER WITH the raw details that survive for its chunks reproduces
the full attention output and mass of those chunks (the general memory learns what the details miss). Otherwise as train_c7.
Train Writer4 with raw details present (bounded per-segment raw store) and a swap-contrast constraint:
loss = CE + KL(full-KV teacher || memory+raw) + hidden cosine + relu(m_raw - (CE_raw_only - CE)) + lam * relu(m_c + KL_own - KL_other_video_memory)."""
import os, sys, json, time, random, argparse, copy, math
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument('--out'); ap.add_argument('--samples', default='data/interrupt_train.json'); ap.add_argument('--n_train', type=int, default=800); ap.add_argument('--max_post', type=int, default=240)
ap.add_argument('--window', type=int, default=4096); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr_scalar', type=float, default=1e-2); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--m_raw', type=float, default=0.1); ap.add_argument('--m_c', type=float, default=0.2); ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--raw_cap', type=int, default=512)
ap.add_argument('--budget_min', type=float, default=400); ap.add_argument('--save_every', type=int, default=20); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--K', type=int, default=4); ap.add_argument('--m', type=int, default=16); ap.add_argument('--route', default='cosine'); ap.add_argument('--merge', default='exact'); ap.add_argument('--span', type=int, default=2)
ap.add_argument('--init', default='runs/r_cosine/ckpt.pt'); ap.add_argument('--drop_ev', type=float, default=0.0); ap.add_argument('--lam_rec', type=float, default=1.0); ap.add_argument('--lam_mass', type=float, default=0.1); ap.add_argument('--nprobe', type=int, default=32); ap.add_argument('--smoke', type=int, default=0)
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
from memc4 import _att
def attn_stats(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1).float(); V = V.repeat_interleave(rep, 1).float()
    lg = q.float() @ K.transpose(-1, -2) / math.sqrt(q.shape[-1]); return torch.softmax(lg, -1) @ V, torch.logsumexp(lg, -1)
def stream_rec(S, writer, W, stores, stats):
    P = S['P']; nC = len(S['spans'])
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0)
    bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}; RAWKV = {}; PROBE = {}; owner = {}; H = None
    for k in range(nC):
        a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
        n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
        win.append((k, b_ - a_)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        with torch.no_grad():
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, W)
        if len(keep) < len(win):
            gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
            with torch.no_grad():
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                    RAWKV[kk] = [(cache.layers[li].keys[:, :, o0:o1].clone(), cache.layers[li].values[:, :, o0:o1].clone()) for li in FULL]
                    sp = S['pos'][:, :, S['spans'][kk][0]:S['spans'][kk][1]]; PROBE[kk] = [queries(Hs[kk], li, sp, n=args.nprobe) for li in FULL]
            apply_keep(cache, win, keep, P); win = keep
            for kk, Kr, Vr, sv in pend:
                uid = writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats)
                for x, y in bank.pop('relabel', []):
                    for c_ in owner:
                        if owner[c_] == x: owner[c_] = y
                    for st in stores.values():
                        if st.mode == 'seg': st.relabel(x, y)
                owner[kk] = uid
                for st in stores.values(): st.add(Kr, Vr, sv, uid if st.mode == 'seg' else kk, kk)
            mem = writer.kv(bank)
    # future probes: tokens of the last chunk (later than every evicted chunk)
    with torch.no_grad(): FUT = [queries(H, li, S['pos'][:, :, S['spans'][nC - 1][0]:S['spans'][nC - 1][1]], n=args.nprobe) for li in FULL]
    return cache, cA, bank, mem, RAWKV, PROBE, owner, FUT
def rec_loss(writer, bank, RAWKV, PROBE, owner, FUT, store=None, excl=()):
    """Unit + surviving raw details of its member chunks must reproduce, for own-token and future probes, the attention output and mass of the full chunks."""
    lo, lm_, errs = 0.0, 0.0, []
    for it in bank['items']:
        mem_ch = [c_ for c_ in RAWKV if owner.get(c_) == it['uid']]
        if not mem_ch: continue
        U = writer.kv(dict(items=[it])); sel = None
        if store is not None and store.K is not None:
            msk = torch.zeros(len(store.ch), dtype=torch.bool, device=DEV)
            for c_ in mem_ch:
                if c_ not in excl: msk |= store.ch == int(c_)
            sel = msk.nonzero().squeeze(1)
        for i in range(len(FULL)):
            Kr = torch.cat([RAWKV[c_][i][0] for c_ in mem_ch], 2); Vr = torch.cat([RAWKV[c_][i][1] for c_ in mem_ch], 2)
            q = torch.cat([PROBE[c_][i] for c_ in mem_ch] + [FUT[i]], 2)
            with torch.no_grad(): o_r, m_r = attn_stats(q, Kr, Vr)
            Ku, Vu = U[i]
            if sel is not None and len(sel): Ku = torch.cat([Ku, store.K[i][:, :, sel]], 2); Vu = torch.cat([Vu, store.V[i][:, :, sel]], 2)
            o_u, m_u = attn_stats(q, Ku, Vu)
            e = (((o_u - o_r) ** 2).sum(-1) / ((o_r ** 2).sum(-1) + 1e-6)).mean(); lo = lo + e; lm_ = lm_ + ((m_u - m_r) ** 2).mean(); errs.append(float(e))
    n = max(1, len(errs)); return lo / n, lm_ / n, (float(np.mean(errs)) if errs else float('nan'))
kl_of = lambda lt, ls: (lt.log_softmax(0).exp() * (lt.log_softmax(0) - ls.log_softmax(0))).sum()
writer.train(); opt.zero_grad(set_to_none=True); t1 = time.time(); prev_items = None
for B, s in DL:
    S = build_gpu(B); q = s['question']; y = torch.tensor([LETTERS.index(s['answer'])], device=DEV); stats = []; seed_of(s['qid'])
    stores = dict(raw=RawStore(args.raw_cap, 'seg'))
    cache, cA, bank, mem, RAWKV, PROBE, owner, FUT = stream_rec(S, writer, args.window, stores, stats)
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
        l_rec, l_mass, rec_err = rec_loss(writer, bank, RAWKV, PROBE, owner, FUT, stores['raw'], set(EVA) if dropped else set())
        loss = ce + kl + hid + h_raw + args.lam * h_c + args.lam_rec * l_rec + args.lam_mass * l_mass
        (loss / args.accum).backward()
        rec.update(loss=float(loss), ce=float(ce), ce_raw=float(ce_raw), kl=float(kl), kl_other=None if kl_o is None else float(kl_o), hid=float(hid),
                   h_raw=float(h_raw), h_c=float(h_c), rec=rec_err, mass=float(l_mass), mem_ok=int(int(ls.argmax()) == int(y)), kl_raw=float(kl_of(lt, lr_)))
        prev_items = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]; del bank, RAWKV, PROBE
    step += 1
    if step % args.accum == 0:
        w = min(1.0, step / (args.accum * 5)); [g.__setitem__('lr', g['base'] * w) for g in opt.param_groups]
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    rec['sec'] = round(time.time() - t1, 1); rec['b_old'] = float(writer.b_old); rec['vgate'] = float(writer.vgate.mean()); t1 = time.time(); hist.append(rec)
    if step % 10 == 0 or step <= 3 or args.smoke:
        h = [x for x in hist[-50:] if 'ce' in x]; ho = [x for x in h if x['kl_other'] is not None]
        hr = [x['rec'] for x in h if 'rec' in x]; print('   unit reconstruction error %.3f mass error %.3f kgate %.3f' % (np.mean(hr) if hr else float('nan'), np.mean([x['mass'] for x in h if 'mass' in x] or [np.nan]), float(writer.kgate.mean())), flush=True)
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
