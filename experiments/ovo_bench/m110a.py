"""ovo-110: m109a.py with the key/value LoRA of m110lora.py (active only in the segment writes), projector + LoRA from --ckpt.
ovo-109 (forward only, no training): where does Qwen3.5-2B look when it answers? Same reads as the ovo-107 LVBench evaluation (m104e.py with
--ckpt results/r107/train_qw/val_step200.pt): carved B1-like stream, segment writes at each segment end by a side forward with the projector, groups by
the same merge rule (at most 51), read = prompt prefix + detail store + recent window + section, nothing masked, question at the stream end. Two reads:
own (this video's segments) and other (the next video in the list, segments cycled to the same count, as m104e.py). At the last prompt token (the
position whose output gives the letter scores) the attention distribution of every query head in the 6 full-attention layers is computed explicitly
(softmax(q k^T * scale + section bias), the same scores the SDPA call uses; the call itself is unchanged) and summed by source:
prefix | detail store | recent window | section | question tokens, and per section group (its 10 entries summed).
Output results/r109/att/<vid>.npz (+ .json with letter scores and layout)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r107/train_qw/val_step200.pt'); ap.add_argument('--outdir', default='results/r109/att'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m90lib as _m90
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
_prev = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
CAP = {'on': False, 'ctx': None, 'out': {}}
def attn109(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if CAP['on'] and _m90.TRN['on'] and li in FULL:
        with torch.no_grad():
            Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq
            sc_ = kw.get('scaling', getattr(module, 'scaling', None)); bias = torch.zeros(nk, device=query.device)
            bz = _m90.TRN['bias'].get(li)
            if bz is not None: nb_ = bz.shape[0]; bias[nc - nb_:nc] = bz.float()
            s = torch.einsum('hd,hkd->hk', query[0, :, -1].float(), key[0].float().repeat_interleave(rep, 0)) * sc_ + bias[None]   # last query row: every key visible
            p = torch.softmax(s, -1); j = FULL.index(li); c = CAP['ctx']; P, no, rec, nb = c['lay'][j]['P'], c['lay'][j]['old'], c['lay'][j]['rec'], c['nb']
            assert nk == P + no + rec + nb + nq, (nk, P, no, rec, nb, nq)
            src = torch.stack([p[:, :P].sum(1), p[:, P:P + no].sum(1), p[:, P + no:P + no + rec].sum(1), p[:, nc - nb:nc].sum(1), p[:, nc:].sum(1)], 1)
            grp = p[:, nc - nb:nc].reshape(Hq, nb // GWS, GWS).sum(-1) if nb else torch.zeros(Hq, 0, device=p.device)
            CAP['out'][li] = (src.cpu().numpy(), grp.cpu().numpy())
    return _prev(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn109
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
ck = torch.load(f'{B}/{args.ckpt}', map_location='cpu'); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; sc_ = float(ck.pop('VIS_RMS'))
proj = Proj100(sc_).to(DEV); proj.load_state_dict({k: v.float() for k, v in ck.items()}); proj.eval(); print('LoRA tensors loaded', LZ.load(lsd), flush=True)
def rd(cache, mp, sid, lay, E=None, BZ=None):
    CAP['out'] = {}; CAP['ctx'] = dict(lay=lay, nb=0 if E is None else E[FULL[0]][0].shape[2]); CAP['on'] = True
    try: lg = [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
    finally: CAP['on'] = False
    assert sorted(CAP['out']) == sorted(FULL)
    return lg, np.stack([CAP['out'][li][0] for li in FULL]), np.stack([CAP['out'][li][1] for li in FULL])
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S)
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; zu = np.load(f'{TL}/{u}.npz'); Wx = zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]
    with torch.no_grad(): SOFT = {'own': proj(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    qs = qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}
    RAW = {k: [None] * nT for k in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for src in SOFT:
                with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                RAW[src][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
    with torch.no_grad():
        nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=hook); tim['carved'] = round(time.time() - t1, 1)
        del VCc; G = groups_for(nT)
        SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        LG = {}; AS = {k: [] for k in SOFT}; AG = {k: [] for k in SOFT}; t1 = time.time()
        for i in qs:
            LG[i] = {}
            for k in SOFT: lg, a_s, a_g = rd(cache, mp, SID[i], lay, *SEC[k]); LG[i][k] = lg; AS[k].append(a_s); AG[k].append(a_g)
        tim['reads'] = round(time.time() - t1, 1)
    np.savez(f'{OD}/{v}.tmp.npz', qids=np.array(qs), src_own=np.stack(AS['own']).astype(np.float32), src_other=np.stack(AS['other']).astype(np.float32),
             grp_own=np.stack(AG['own']).astype(np.float32), grp_other=np.stack(AG['other']).astype(np.float32), tiles=np.array(T30), groups_first=np.array([g[0] for g in G]), groups_last=np.array([g[-1] for g in G]))
    os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    info = dict(video=v, other=u, nC=nC, nT=nT, G=len(G), lay=lay, sec=tim, lg={str(i): LG[i] for i in qs}, gpu=torch.cuda.get_device_name(0), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1),
                src_names=['prefix', 'detail', 'recent', 'section', 'question'], full_layers=list(FULL), heads=int(AS['own'][0].shape[1]))
    if args.smoke:
        R7 = {r['id']: r for r in map(json.loads, open(f'{B}/results/r107/lvb/{v}.jsonl')) if r['kind'] == 'q'}
        info['CHECK_letter_scores_equal_ovo107'] = {k: all(LG[i][k] == R7[i]['lg'][k] for i in qs) for k in SOFT}
        info['CHECK_max_letter_diff'] = {k: max(max(abs(a - b) for a, b in zip(LG[i][k], R7[i]['lg'][k])) for i in qs) for k in SOFT}
        info['CHECK_answers_equal'] = {k: sum(int(np.argmax(LG[i][k]) == np.argmax(R7[i]['lg'][k])) for i in qs) for k in SOFT}
        mg = lambda l: float(sorted(l)[-1] - sorted(l)[-2])
        info['CHECK_disagree_ovo107_top2_gap'] = {k: [round(mg(R7[i]['lg'][k]), 4) for i in qs if np.argmax(LG[i][k]) != np.argmax(R7[i]['lg'][k])] for k in SOFT}
        info['CHECK_median_top2_gap_ovo107'] = {k: round(float(np.median([mg(R7[i]['lg'][k]) for i in qs])), 4) for k in SOFT}
        info['CHECK_attention_rows_sum'] = [float(np.stack(AS[k]).sum(-1).min()) for k in SOFT] + [float(np.stack(AS[k]).sum(-1).max()) for k in SOFT]
        info['CHECK_groups_sum_equals_section'] = float(max(np.abs(np.stack(AG[k]).sum(-1) - np.stack(AS[k])[..., 3]).max() for k in SOFT)); info['ovo107_gpu'] = [r for r in map(json.loads, open(f'{B}/results/r107/lvb/{v}.jsonl')) if r['kind'] == 'video'][0]['gpu']
    json.dump(info, open(f'{OD}/{v}.json', 'w')); print('ATT', json.dumps({k: info[k] for k in info if k != 'lg'}), flush=True)
    del S, cache, RAW, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ckpt', args.ckpt, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.npz'): one(v)
print('ALL_DONE', flush=True)
