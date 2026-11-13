"""ovo-104 stage 1 warm-up (offline, not in the stream). One Vript 30-s segment: WeMM-2B vector -> projector (Proj100, m=8, from scratch)
-> 8 soft tokens; side forward of <|vision_start|> + soft + <|vision_end|> right after the stream prompt prefix, keep only the KV of those 10
tokens in the full-attention layers (DeltaNet state reset to the prefix state = KV-only read, as ovo-97); then the description prompt and
teacher-forced target description (Vript captions of the segment, <= 200 tokens): loss = mean token cross-entropy. Qwen and WeMM frozen.
Every validation point also saves the projector weights (val_step<N>.pt); --stop N ends after step N.
Validation (val videos): cross-entropy with the own segment, with a segment of another validation video (same target text), and with no
segment. Resumable (state.pt every --save_every steps)."""
import os, sys, json, time, math, random, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=float, default=2.0); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--out', default='results/r104/warm'); ap.add_argument('--save_every', type=int, default=100); ap.add_argument('--nval', type=int, default=400)
ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--seed', type=int, default=104); ap.add_argument('--stop', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
ST = [o for o in load_streams() if os.path.exists(f"{TD4}/{o['stream']}.npz")]
def items(split):
    X = []
    for o in ST:
        if o['split'] != split: continue
        z = np.load(f"{TD4}/{o['stream']}.npz"); W = z['tile'].astype(np.float32)
        for t in range(len(W)):
            tg = target_ids(o, [t])
            if len(tg) > 8: X.append((o['stream'], t, W[t], tg))
    return X
TR, VA = items('train'), items('val'); random.Random(0).shuffle(VA); VA = VA[:args.nval]
print('train segments', len(TR), 'val segments', len(VA), 'streams', len(ST), flush=True)
with torch.no_grad(): c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
for li in FULL: c0.layers[li].keys = c0.layers[li].keys.detach(); c0.layers[li].values = c0.layers[li].values.detach()
ST0 = {i: (r.detach().clone(), cv.detach().clone()) for i, (r, cv) in lin_states(c0).items()}; N0 = {li: c0.layers[li].keys.shape[2] for li in FULL}
RMSF = f'{OUT}/vis_rms.json'
if not os.path.exists(RMSF):
    o = next(o for o in ST if o['split'] == 'train'); pairs = decode_vript(dict(o, segs=o['segs'][:1], nC=o['segs'][0]['lb'] - o['segs'][0]['la']))[:48]
    Bc = build_inp_pairs(pairs); S = build_gpu(Bc); json.dump(dict(vis_rms=vis_rms(S), stream=o['stream']), open(RMSF, 'w')); del S, Bc, pairs
VIS_RMS = json.load(open(RMSF))['vis_rms']; proj = Proj100(VIS_RMS).to(DEV); print('VIS_RMS', VIS_RMS, 'params', sum(p.numel() for p in proj.parameters()), flush=True)
nsteps = 2 if args.smoke else int(math.ceil(len(TR) * args.epochs / args.bs))
opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, nsteps))))))
MPQ = QMP + GWS
def seg_kv(soft):
    """soft (m, D) -> {li: (1, NKV, 10, d)} KV of the 10 segment tokens after the prefix; c0 restored (KV and DeltaNet state)."""
    e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (QMP + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    lm(inputs_embeds=e, position_ids=p, past_key_values=c0, use_cache=True)
    E = {li: (c0.layers[li].keys[:, :, N0[li]:], c0.layers[li].values[:, :, N0[li]:]) for li in FULL}
    for li in FULL: c0.layers[li].keys = c0.layers[li].keys[:, :, :N0[li]].detach(); c0.layers[li].values = c0.layers[li].values[:, :, :N0[li]].detach()
    set_lin(c0, {i: (r.clone(), cv.clone()) for i, (r, cv) in ST0.items()}); return E, {li: torch.zeros(GWS, device=DEV) for li in FULL}
def ce_none(tg): return desc_ce(c0, QMP, tg)
@torch.no_grad()
def validate(tag):
    proj.eval(); own, oth, non = [], [], []
    for j, (s, t, w, tg) in enumerate(VA):
        k = (j + 1) % len(VA)
        while VA[k][0] == s: k = (k + 1) % len(VA)
        so = proj(torch.from_numpy(w)[None].to(DEV))[0]; sx = proj(torch.from_numpy(VA[k][2])[None].to(DEV))[0]
        own.append(float(desc_ce(c0, MPQ, tg, *seg_kv(so)))); oth.append(float(desc_ce(c0, MPQ, tg, *seg_kv(sx)))); non.append(float(ce_none(tg)))
    own, oth, non = map(np.array, (own, oth, non)); proj.train()
    r = dict(tag=tag, n=len(own), ce_own=float(own.mean()), ce_other=float(oth.mean()), ce_none=float(non.mean()), own_lt_other=int((own < oth).sum()))
    print('VAL', json.dumps(r), flush=True); open(f'{OUT}/val.jsonl', 'a').write(json.dumps(r) + '\n'); return own, oth, non
SP = f'{OUT}/state.pt'; start = 0
if os.path.exists(SP) and not args.smoke:
    st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']
    random.setstate(st['py']); torch.set_rng_state(st['cpu']); print('RESUMED at step', start, flush=True)
order = list(range(len(TR))); random.Random(args.seed).shuffle(order); order = (order * int(math.ceil(args.epochs + 1)))
if start == 0 and not args.smoke: validate('init')
if args.smoke:
    VA = VA[:8]; validate('smoke_init')
    s, t, w, tg = TR[0]; so = proj(torch.from_numpy(w)[None].to(DEV))[0]
    with torch.no_grad():
        a = float(desc_ce(c0, MPQ, tg, *seg_kv(so))); b = float(desc_ce(c0, MPQ, tg, *seg_kv(so)))
        K1 = {li: c0.layers[li].keys.clone() for li in FULL}; L1 = lin_states(c0)
    print('CHECK repeat ce bitwise', a == b, 'c0 restored', all(c0.layers[li].keys.shape[2] == N0[li] for li in FULL), all(torch.equal(L1[i][0], ST0[i][0]) for i in ST0), flush=True)
t0 = time.time(); proj.train()
for step in range(start, nsteps):
    tot = 0.0; ntk = 0
    for b in range(args.bs):
        s, t, w, tg = TR[order[step * args.bs + b]]
        so = proj(torch.from_numpy(w)[None].to(DEV))[0]; l = desc_ce(c0, MPQ, tg, *seg_kv(so)); (l / args.bs).backward(); tot += float(l)
    gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
    if step % 10 == 0 or args.smoke: print('STEP', json.dumps(dict(step=step + 1, of=nsteps, ce=round(tot / args.bs, 4), gn=round(gn, 3), lr=sched.get_last_lr()[0], el=round(time.time() - t0))), flush=True)
    if (step + 1) % args.save_every == 0 and not args.smoke:
        torch.save(dict(proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1, py=random.getstate(), cpu=torch.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    if (step + 1) % (args.save_every * 5) == 0 and not args.smoke:
        torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), f'{OUT}/val_step{step + 1}.pt')   # weights of every validation point
        validate(f'step{step + 1}')
    if args.stop and step + 1 >= args.stop: break
if not args.smoke:
    torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), f'{OUT}/final.pt')
    own, oth, non = validate('final'); np.savez(f'{OUT}/val_final.npz', own=own, oth=oth, non=non, sid=np.array([x[0] for x in VA]), t=np.array([x[1] for x in VA]))
print('ALL_DONE', flush=True)
