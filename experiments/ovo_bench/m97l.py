"""ovo-97 LVBench evaluation in ovo-96's masked setting (ovo-51's 20 videos / 314 q; detail store and recent window masked; the question
sees ovo-85's full prompt prefix: KV + DeltaNet/conv state after it). Evidence = ovo-83 30-s tiles overlapping the question's ovo-83 'own'
span; other video = same tile indices of the next qsel51 video (cycled). Each segment = <|vision_start|> + 8 soft tokens + <|vision_end|>.
For each projector (old = ovo-85 abl_distill, new = ovo-97 trained for the KV-only path) and each source (own / other):
  re-feed  segments as input right before the question (all 32 layers see them)              [ovo-96 level 1, same code]
  KV-only  the segments' KV in the 8 full-attention layers, DeltaNet/conv reset to after-prefix [ovo-96 level 2, same code]
plus question only. Smoke: (a) the training read path (kvread.kv_lm) vs this KV-only code on a freshly initialised projector;
(b) old projector re-feed / KV-only / q-only vs ovo-96's stored per-question scores."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--new', default='results/r97/ckpt/kvonly_distill.pt'); ap.add_argument('--outdir', default='results/r97/lvb')
ap.add_argument('--smoke', type=int, default=0); args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import m90lib, memc as _mc
from kvread import kv_lm, prefix_state
VSTART, VEND = _mc.VSTART, _mc.VEND; PAD = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
PJ = {'old': load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8)}
if os.path.exists(f'{B}/{args.new}'): PJ['new'] = load_proj(f'{B}/{args.new}', 8)
else: assert args.smoke, 'new checkpoint missing'
torch.manual_seed(85); PF = Proj(PJ['old'].scale, 8).to(DEV)   # freshly initialised projector (smoke check a)
for p in list(PJ.values()) + [PF]: p.eval()
@torch.no_grad()
def read_in(cache, pos0, embs, sid):
    st = lin_states(cache); orig = kv_of(cache); BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs + [EMB(sid)])[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True); return lscore(out.last_hidden_state[0, -1]).float().cpu()
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
@torch.no_grad()
def seg_pass(cache, pos0, embs):
    st = lin_states(cache); orig = kv_of(cache); N0 = {li: orig[li][0].shape[2] for li in FULL}; BST.update(on=True, calls=0)
    try:
        e = torch.cat(embs)[None]; L = e.shape[1]; p = (pos0 + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        kv = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
        return kv, L
    finally:
        BST['on'] = False; set_kv(cache, orig); set_lin(cache, st)
def qp(cache, mp, sid, E=None):
    BZ = {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL} if E is not None else None
    return qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0].float().cpu()
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
PST = prefix_state(pq.tolist())
def one(v):
    t0 = time.time(); nC = need[v]
    z = np.load(f'{B}/results/r83/v/{v}.npz'); T = [(int(a), int(b)) for a, b in z['tiles']]; keep = [t for t, (a, b) in enumerate(T) if b <= nC]; T = [T[t] for t in keep]
    Wo = z['tile'].astype(np.float32)[keep]; q83 = [int(u) for u in z['qids']]; own = z['own']
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{B}/results/r83/v/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(len(T)) % len(zu['tile'])]
    with torch.no_grad():
        SOFT = {(pn, src): P_(torch.from_numpy(W_).to(DEV)) for pn, P_ in PJ.items() for src, W_ in (('own', Wo), ('oth', Wx))}
        SOFT[('fresh', 'own')] = PF(torch.from_numpy(Wo).to(DEV))
    EV = EMB(torch.tensor([VSTART, VEND], device=DEV)); seg_emb = lambda key, t: torch.cat([EV[:1], SOFT[key][t], EV[1:]])
    c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    SMK = {}; rows = []; qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    R96 = {}
    if args.smoke:
        for l in open(f'{B}/results/r96/v/{v}.jsonl'):
            r = json.loads(l)
            if r['kind'] == 'q': R96[int(r['id'])] = r['lg']
    with torch.no_grad():
        for i in qs:
            x = QALL[i]; sid = suffix(x, post_q); qi = q83.index(i); s0, s1 = [int(w) for w in own[qi]]
            evt = [t for t, (a, b) in enumerate(T) if a < s1 and b > s0]; assert evt, i
            LG = {'qonly': read_in(c0, QMP, [], sid)}
            for (pn, src) in SOFT:
                embs = [seg_emb((pn, src), t) for t in evt]
                LG[f'refeed_{pn}_{src}'] = read_in(c0, QMP, embs, sid)
                kv, Lseg = seg_pass(c0, QMP, embs); LG[f'kvonly_{pn}_{src}'] = qp(c0, QMP + Lseg, sid, {li: kv[li] for li in FULL})
            if args.smoke:
                ids = pq.tolist() + sum([[VSTART] + [-1] * 8 + [VEND] for _ in evt], []) + sid.tolist(); soft = torch.cat([SOFT[('fresh', 'own')][t] for t in evt])
                o = kv_lm([(ids, soft)], PST, PAD, len(pq), hid=False); a_ = lscore(o.last_hidden_state[0, -1]).float().cpu()
                SMK.setdefault('train_path_vs_kvonly_fresh_maxabs', []).append(round(float((a_ - LG['kvonly_fresh_own']).abs().max()), 4))
                SMK.setdefault('train_path_vs_kvonly_fresh_same_letter', []).append(bool(a_.argmax() == LG['kvonly_fresh_own'].argmax()))
                for k, k96 in (('refeed_old_own', 'L1_own'), ('kvonly_old_own', 'L2_own'), ('qonly', 'qonly_prefixpos'), ('refeed_old_oth', 'L1_oth'), ('kvonly_old_oth', 'L2_oth')):
                    SMK.setdefault(f'{k}_vs_ovo96_maxabs', []).append(round(float((LG[k] - torch.tensor(R96[i][k96])).abs().max()), 4))
            rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], evt=evt, lg={k: [round(float(a), 4) for a in l] for k, l in LG.items()}))
    vrow = dict(kind='video', video=v, nC=nC, sec=round(time.time() - t0, 1), other_video=u, smoke_checks=SMK, gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'q', len(rows), 'sec', vrow['sec'], 'right', right, 'smoke', SMK, flush=True)
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else VALL
for v in vids: one(v)
print('ALL_DONE', flush=True)
