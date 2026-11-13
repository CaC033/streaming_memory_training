"""ovo-111 stage 0 (no training): headroom on long concatenated validation streams. Each VideoMarathon validation video with multiple-choice
questions starts one stream; other validation videos are appended (seeded shuffle, each added only if the total stays <= 6000 s, stop at >= 4800 s,
at most 3 videos) -> about 1.5 h (lead 2026-11-13: not 2 h). Only the first video's multiple-choice questions are asked, at the end of the whole stream (prompts as ovo-106/107).
Per stream and detail budget (--budgets, per full-attention layer, the 512-entry segment section carved from the same budget): one B1-like stream;
at every 30-s segment end the segment is written by a side forward from the current stream state with the projector (ovo-104 warm-up final, the
start of ovo-107/110) and the key/value LoRA of ovo-110 at B = 0 (identical to no LoRA). Reads: none (section carved, not read) / own (this
stream's segments) / other (the next stream's segment vectors in this stream's slots, by time proportion) / masked_* (detail store removed:
prefix + recent window + DeltaNet stream-end state) / qonly (prompt prefix only, question at the stream-end position).
--single 1: streams of one video only (8K budget check against the ovo-110 step-0 validation)."""
import os, sys, json, time, random, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--budgets', default='2048,8192')
ap.add_argument('--out', default='results/r111/stage0'); ap.add_argument('--single', type=int, default=0); ap.add_argument('--only', default=''); ap.add_argument('--init', default='results/r104/warm/final.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m110lora as LZ
LZ.install(lm, FULL)
GPU = torch.cuda.get_device_name(0); OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
QW = json.load(open(f'{B}/results/r107/qonly_train.json')); seed_of = lambda x: int(hashlib.md5(x['vid'].encode()).hexdigest()[:6], 16)
VAL = [x for x in QA if x['split'] == 'val']
def compose(first, pool, seed):
    others = [y for y in pool if y['vid'] != first['vid']]; random.Random(seed).shuffle(others); segs = [first]; tot = first['nC']
    for y in others:
        if tot >= 4800 or len(segs) >= 3: break
        if tot + y['nC'] <= 6000: segs.append(y); tot += y['nC']
    return segs
STREAMS = [[x] if args.single else compose(x, VAL, 111 + j) for j, x in enumerate(VAL) if any(q['fmt'] == 'mc' for q in x['questions'])]
json.dump([dict(first=s[0]['vid'], videos=[y['vid'] for y in s], nC=[y['nC'] for y in s], total=sum(y['nC'] for y in s)) for s in STREAMS], open(f'{OUT}/streams.json', 'w'), indent=1)
proj = load_proj100(f'{B}/{args.init}'); proj.eval(); BUD = [int(b) for b in args.budgets.split(',')]
def tiles_of(segs):
    W, KE, off = [], [], 0
    for y in segs:
        z = np.load(f"{TD6}/{y['vid']}.npz"); W.append(z['tile'].astype(np.float32)); KE += [int(k) + off for k in z['kend']]; off += y['nC']
    return np.concatenate(W), KE
@torch.no_grad()
def one(j):
    segs = STREAMS[j]; part = STREAMS[(j + 1) % len(STREAMS)]; x = segs[0]; t0 = time.time(); tot = sum(y['nC'] for y in segs)
    pairs = decode_vript(dict(nC=tot, segs=[dict(video=y['vid'], la=0, lb=y['nC']) for y in segs])); td = time.time() - t0
    W, kends = tiles_of(segs); Wp, _ = tiles_of(part); nT = len(kends)
    Wx = Wp[np.minimum((np.arange(nT) * len(Wp) / nT).astype(int), len(Wp) - 1)]
    SOFT = {'own': proj(torch.from_numpy(W).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    Bc = build_inp_pairs(pairs); del pairs; S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == tot, (nC, tot); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tv = time.time() - t1
    qs = [(i, q) for i, q in enumerate(x['questions']) if q['fmt'] == 'mc']; blind = {r_['i']: r_['blind'] for r_ in QW[x['vid']]['recs']}
    LG = {i: {} for i, _ in qs}; tim = dict(decode=round(td, 1), vision=round(tv, 1))
    c0 = fwd(S, 0, P, None)
    for i, q in qs: LG[i]['qonly'] = [round(float(a), 4) for a in qa_read(c0, mp, q)[1]]
    del c0
    SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    info = {}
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
        t1 = time.time(); cache, lay, st = stream100(S, seed_of(x), VCc, nsched, nsec, hook=hook); tim[f'stream_{bud}'] = round(time.time() - t1, 1)
        G = groups_for(nT); SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        t1 = time.time()
        for i, q in qs:
            LG[i][f'none_{bud}'] = [round(float(a), 4) for a in qa_read(cache, mp, q)[1]]
            for k in SOFT: LG[i][f'{k}_{bud}'] = [round(float(a), 4) for a in qa_read(cache, mp, q, *SEC[k])[1]]
        set_kv(cache, masked_kv(cache, lay))
        for i, q in qs:
            LG[i][f'masked_none_{bud}'] = [round(float(a), 4) for a in qa_read(cache, mp, q)[1]]
            for k in SOFT: LG[i][f'masked_{k}_{bud}'] = [round(float(a), 4) for a in qa_read(cache, mp, q, *SEC[k])[1]]
        n1 = int(np.load(f"{TD6}/{x['vid']}.npz")['tile'].shape[0]); g1 = [g for g in G if g[0] < n1]
        info[bud] = dict(G=len(G), lay=lay, over_budget=st['over_base_max'], section_entries=len(G) * GWS, segs=nT, segs_first=n1, groups_with_first=len(g1),
                         segs_per_group_all=round(nT / len(G), 2), segs_per_group_first=round(float(np.mean([len([t for t in g if t < n1]) for g in g1])), 2))
        tim[f'reads_{bud}'] = round(time.time() - t1, 1)
        print('LAYOUT', x['vid'], 'budget', bud, json.dumps(dict(per_layer=[dict(layer=li, prefix=lay[j_]['P'], detail_store=lay[j_]['old'], recent=lay[j_]['rec'], section=len(G) * GWS) for j_, li in enumerate(FULL)], **{k: v for k, v in info[bud].items() if k != 'lay'})), flush=True)
        del cache, RAW, SEC; torch.cuda.empty_cache()
    rows = [dict(kind='q', vid=x['vid'], i=i, gt=q['gt'], blind=blind[i], lg=LG[i]) for i, q in qs]
    vrow = dict(kind='stream', first=x['vid'], videos=[y['vid'] for y in segs], partner_first=part[0]['vid'], nC=nC, nT=nT, info={str(k): v for k, v in info.items()}, sec=tim, gpu=GPU,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    with open(f"{OUT}/{x['vid']}.jsonl.tmp", 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f"{OUT}/{x['vid']}.jsonl.tmp", f"{OUT}/{x['vid']}.jsonl")
    print('STREAM', json.dumps(dict(vrow, right={k: sum(int(np.argmax(r['lg'][k]) == r['gt']) for r in rows) for k in rows[0]['lg']})), flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
todo = [j for j in range(len(STREAMS)) if j % args.nparts == args.part and (not args.only or STREAMS[j][0]['vid'] in args.only.split(','))]
print('part', args.part, 'streams', [(STREAMS[j][0]['vid'], sum(y['nC'] for y in STREAMS[j])) for j in todo], 'gpu', GPU, flush=True)
for j in todo:
    if not os.path.exists(f"{OUT}/{STREAMS[j][0]['vid']}.jsonl"): one(j)
print('ALL_DONE', flush=True)
