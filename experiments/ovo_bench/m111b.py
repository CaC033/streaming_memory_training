"""ovo-111 stage 0b (no training; lead 2026-11-13): same 60 old validation streams (data/vmt/streams_val.json), same 209 multiple-choice questions,
same start as stage 0 (ovo-104 warm-up projector, key/value LoRA at B = 0), budgets 2048 and 8192. At question time every detail-store entry
whose source second (stream100 keeps each entry's token position per layer and KV head; token -> 1-s chunk of the stream) lies in
[evidence start - 1 s, evidence end + 1 s] is masked, per (layer, KV head), by -inf in an explicit attention pass (the 6 full-attention layers;
only layers 3/7/11 hold a detail store). Prompt prefix, recent window and segment section are never masked; questions whose evidence still
overlaps the recent window are counted. Reads per question and budget:
  none_<b>        normal path, nothing masked (must equal stage 0 'none' bitwise)
  nonex_<b>       explicit per-head path, nothing masked (the control the deletions are compared with)
  del_none_<b>    evidence entries masked, no segments;  del_own_<b> / del_other_<b>  masked + own / other video's segments (other = partner's
                  segment vectors in this stream's slots by time proportion, as stage 0)
Per question: entries masked per store layer (mean over KV heads), evidence-in-recent flag. Blind labels and question-only scores copied from
the stage-0 rows. -> results/r111/stage0b/<target>.jsonl"""
import os, sys, json, time, random, argparse, hashlib, inspect
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--budgets', default='2048,8192')
ap.add_argument('--out', default='results/r111/stage0b'); ap.add_argument('--stage0', default='results/r111/stage0'); ap.add_argument('--only', default=''); ap.add_argument('--init', default='results/r104/warm/final.pt')
ap.add_argument('--streams', default='data/vmt/streams_val.json'); ap.add_argument('--pad', type=float, default=1.0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m104lib as _m4, m110lora as LZ, m100lib as _m0, m90lib as _m9
LZ.install(lm, FULL)
# stream100 that also returns each layer's kept detail-store token positions (per KV head) and the recent-window token positions
_src = inspect.getsource(_m0.stream100).replace('def stream100(', 'def stream100b(')
_old = "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]"; assert _old in _src
_src = _src.replace(_old, "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok), otok=otok[j].clone(), rtok=rtok.clone()) for j in range(NL)]"); exec(_src, _m0.__dict__); stream100b = _m0.stream100b
# explicit attention with a per-KV-head mask over the cache entries (HM[li]: (NKV, n_cache) bool, True = masked); otherwise the m90lib patch
HM = {}; _a90 = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn0b(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in HM): return _a90(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device
    i = torch.arange(nq, device=dev)[:, None]; j = torch.arange(nk, device=dev)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=dev).masked_fill(j > nc + i, float('-inf'))
    bz = _m9.TRN['bias'].get(li)
    if bz is not None:
        nb = bz.shape[0]; m = torch.cat([m[:, :nc - nb], m[:, nc - nb:nc] + bz.float()[None], m[:, nc:]], 1)
    _m9.TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk; hm = HM[li]; assert hm.shape[0] == Hk
    mh = m[None].repeat(Hk, 1, 1); mh[:, :, :hm.shape[1]] = mh[:, :, :hm.shape[1]].masked_fill(hm[:, None, :], float('-inf'))
    s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0][:, None].transpose(-1, -2)).float() * sc_ + mh[:, None]
    p = torch.softmax(s, -1); del s
    o = torch.matmul(p.to(value.dtype), value[0][:, None]).reshape(1, Hq, nq, d); return o.transpose(1, 2).contiguous(), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn0b
AV = f'{B}/data/vmt/all'; os.makedirs(f'{AV}/v2', exist_ok=True); _m4.VD = AV
GPU = torch.cuda.get_device_name(0); OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
ST = json.load(open(f'{B}/{args.streams}')); BYT = {s['target']: s for s in ST}; QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
def link(pc):
    dst = f"{AV}/v2/{pc['stem']}.mp4"
    if not os.path.exists(dst): os.symlink(f"{B}/data/vript/v2/{pc['stem']}.mp4" if pc['source'] == 'Panda-70M' else f"{B}/data/vmt/v2/{pc['stem']}.mp4", dst)
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
proj = load_proj100(f'{B}/{args.init}'); proj.eval(); BUD = [int(b) for b in args.budgets.split(',')]
def mcq(x, k=0):
    n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
rnd = lambda t: [round(float(a), 4) for a in t]
def ev_window(s, q):
    """evidence of q in stream seconds, padded by args.pad."""
    stem = q.get('stem', s['target']); pcs = [pc for pc in s['pieces'] if pc['stem'] == stem]; assert len(pcs) == 1, (q['id'], len(pcs)); pc = pcs[0]; ev = QF[q['id']]['ev']
    return pc['off'] + ev[0] - pc['la'] - args.pad, pc['off'] + ev[1] - pc['la'] + args.pad
@torch.no_grad()
def one(s):
    t0 = time.time(); part = BYT[s['partner']]; S0 = {json.loads(l)['id']: json.loads(l) for l in open(f"{B}/{args.stage0}/{s['target']}.jsonl") if json.loads(l)['kind'] == 'q'}
    for pc in s['pieces']: link(pc)
    pairs = decode_vript(dict(nC=s['nC'], segs=[dict(video=pc['stem'], la=pc['la'], lb=pc['lb']) for pc in s['pieces']])); td = time.time() - t0
    W = np.concatenate([tiles(pc) for pc in s['pieces']]); Wp = np.concatenate([tiles(pc) for pc in part['pieces']]); nT = len(W); assert nT == s['nT'] == len(s['kends'])
    Wx = Wp[np.minimum((np.arange(nT) * len(Wp) / nT).astype(int), len(Wp) - 1)]
    SOFT = {'own': proj(torch.from_numpy(W).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    Bc = build_inp_pairs(pairs); del pairs; S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == s['nC'], (nC, s['nC']); mp = maxpos(S, nC - 1)
    starts = torch.tensor([sp[0] for sp in S['spans']], device=DEV); chunk_of = lambda tok: torch.searchsorted(starts, tok, right=True) - 1
    t1 = time.time(); VCc = vision_all(S); tim = dict(decode=round(td, 1), vision=round(time.time() - t1, 1))
    qs = [q for q in s['qs'] if q['fmt'] == 'mc']; LG = {q['id']: {} for q in qs}; DEL = {q['id']: {} for q in qs}
    kends = s['kends']; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    info = {}; chk = {}
    for bud in BUD:
        RAW = {k: [None] * nT for k in SOFT}
        def hook(k, cache):
            if k not in SIDE_AT: return
            st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            for t in SIDE_AT[k]:
                for src in SOFT:
                    with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                    RAW[src][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                    for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                    set_lin(cache, st_lin)
        nsched = [min(bud, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        t1 = time.time(); cache, lay, st = stream100b(S, seed_of(s['target']), VCc, nsched, nsec, hook=hook); tim[f'stream_{bud}'] = round(time.time() - t1, 1)
        G = groups_for(nT); assert len(G) == nT, ('section merged', len(G), nT)
        SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        NKV = cache.layers[FULL[0]].keys.shape[1]; OCH = [chunk_of(lay[j]['otok']) for j in range(len(FULL))]; RCH = chunk_of(lay[0]['rtok']); rset = set(RCH.tolist())
        zero = {li: torch.zeros(NKV, cache.layers[li].keys.shape[2], dtype=torch.bool, device=DEV) for li in FULL}
        for j, li in enumerate(FULL): assert cache.layers[li].keys.shape[2] == lay[j]['P'] + lay[j]['old'] + lay[j]['rec']
        for qi, q in enumerate(qs):
            x = mcq(QF[q['id']]); a, b = ev_window(s, q)
            LG[q['id']][f'none_{bud}'] = rnd(qa_read(cache, mp, x)[1])
            HM.clear(); HM.update(zero); LG[q['id']][f'nonex_{bud}'] = rnd(qa_read(cache, mp, x)[1])
            hm = {}; nd = []
            for j, li in enumerate(FULL):
                h_ = zero[li].clone(); P_, no = lay[j]['P'], lay[j]['old']
                if no:
                    ch = OCH[j]; inw = ((ch + 1) > a) & (ch < b); h_[:, P_:P_ + no] = inw; nd.append(round(float(inw.sum(1).float().mean()), 1))
                else: nd.append(0.0)
                hm[li] = h_
            HM.clear(); HM.update(hm)
            LG[q['id']][f'del_none_{bud}'] = rnd(qa_read(cache, mp, x)[1])
            for k in SOFT: LG[q['id']][f'del_{k}_{bud}'] = rnd(qa_read(cache, mp, x, *SEC[k])[1])
            HM.clear()
            inrec = any((c + 1) > a and c < b for c in rset)
            DEL[q['id']][str(bud)] = dict(masked_per_layer=nd, masked_total_mean_heads=round(sum(nd), 1), evidence_in_recent=int(inrec), evidence_seconds=[round(a + args.pad, 1), round(b - args.pad, 1)])
        info[bud] = dict(G=len(G), section_entries=len(G) * GWS, over_budget=st['over_base_max'], recent_seconds=[int(RCH.min()), int(RCH.max())] if len(RCH) else None,
                         per_layer=[dict(layer=li, prefix=lay[j]['P'], detail_store=lay[j]['old'], recent=lay[j]['rec']) for j, li in enumerate(FULL)])
        chk[bud] = dict(none_equal_stage0=sum(LG[i][f'none_{bud}'] == S0[i]['lg'][f'none_{bud}'] for i in LG), n=len(LG))
        print('LAYOUT', s['target'], 'budget', bud, json.dumps(info[bud]), json.dumps(chk[bud]), flush=True)
        del cache, RAW, SEC; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=q['id'], target=s['target'], stem=q.get('stem', s['target']), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], whole=QF[q['id']]['whole'], dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'],
                 right_each=S0[q['id']]['right_each'], blind=S0[q['id']]['blind'], lg=dict(LG[q['id']], qonly=S0[q['id']]['lg']['qonly'], **{f's0_{k}': v for k, v in S0[q['id']]['lg'].items() if k != 'qonly'}), deleted=DEL[q['id']]) for q in qs]
    vrow = dict(kind='stream', target=s['target'], partner=s['partner'], nC=nC, nT=nT, t_q=s['t_q'], pieces=len(s['pieces']), info={str(k): v for k, v in info.items()}, check=chk, sec=tim, gpu=GPU, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    with open(f"{OUT}/{s['target']}.jsonl.tmp", 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f"{OUT}/{s['target']}.jsonl.tmp", f"{OUT}/{s['target']}.jsonl")
    print('STREAM', json.dumps(dict(vrow, n_mc=len(rows), right={k: sum(int(np.argmax(r['lg'][k]) == r['gt']) for r in rows) for k in (rows[0]['lg'] if rows else {}) if not k.startswith('s0_')})), flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
todo = [s for j, s in enumerate(ST) if j % args.nparts == args.part and (not args.only or s['target'] in args.only.split(','))]
print('part', args.part, 'streams', len(todo), 'gpu', GPU, flush=True)
for s in todo:
    if not os.path.exists(f"{OUT}/{s['target']}.jsonl"): one(s)
print('ALL_DONE', flush=True)
