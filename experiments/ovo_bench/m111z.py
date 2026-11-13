"""ovo-111 stage 0 (no training): headroom on the validation streams of data/vmt/streams_val.json ("ask within 51 segments": fillers before +
target + fillers after, question at the end of the stream, section never full). Per stream: pieces decoded at 2 fps (data/vmt/all/v2 = links to
data/vmt/v2 and data/vript/v2); blind test of every multiple-choice question at the question position (prompt prefix only, 3 option orders: original
and two cyclic shifts, right in >= 2 of 3 = answerable without the video); then per detail budget (--budgets, per full-attention layer; the section is
carved from the same budget) one stream with segment writes at every 30-s segment end (projector = ovo-104 warm-up final = start of ovo-107/110,
key/value LoRA of ovo-110 at B = 0), reads: none / own / other (partner stream's segment vectors in this stream's slots by time proportion) /
masked_none / masked_own / masked_other / qonly. Multiple-choice prompt as ovo-106 (= LVBench). -> results/r111/stage0/<target>.jsonl."""
import os, sys, json, time, random, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--budgets', default='2048,8192')
ap.add_argument('--out', default='results/r111/stage0'); ap.add_argument('--only', default=''); ap.add_argument('--init', default='results/r104/warm/final.pt'); ap.add_argument('--streams', default='data/vmt/streams_val.json')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m104lib as _m4, m110lora as LZ
LZ.install(lm, FULL)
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
@torch.no_grad()
def one(s):
    t0 = time.time(); part = BYT[s['partner']]
    for pc in s['pieces']: link(pc)
    pairs = decode_vript(dict(nC=s['nC'], segs=[dict(video=pc['stem'], la=pc['la'], lb=pc['lb']) for pc in s['pieces']])); td = time.time() - t0
    W = np.concatenate([tiles(pc) for pc in s['pieces']]); Wp = np.concatenate([tiles(pc) for pc in part['pieces']]); nT = len(W); assert nT == s['nT'] == len(s['kends'])
    Wx = Wp[np.minimum((np.arange(nT) * len(Wp) / nT).astype(int), len(Wp) - 1)]
    SOFT = {'own': proj(torch.from_numpy(W).to(DEV)), 'other': proj(torch.from_numpy(Wx).to(DEV))}
    Bc = build_inp_pairs(pairs); del pairs; S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == s['nC'], (nC, s['nC']); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tv = time.time() - t1; tim = dict(decode=round(td, 1), vision=round(tv, 1))
    qs = [q for q in s['qs'] if q['fmt'] == 'mc']; LG = {q['id']: {} for q in qs}; BL = {}
    c0 = fwd(S, 0, P, None)
    for q in qs:
        x = QF[q['id']]; rr = []
        for k in range(3):
            q2 = mcq(x, k); sc = qa_read(c0, mp, q2)[1]; rr.append(int(int(sc.argmax()) == q2['gt']))
            if k == 0: LG[q['id']]['qonly'] = rnd(sc)
        BL[q['id']] = dict(right_each=rr, blind=int(sum(rr) >= 2))
    del c0
    kends = s['kends']; SIDE_AT = {}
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
        t1 = time.time(); cache, lay, st = stream100(S, seed_of(s['target']), VCc, nsched, nsec, hook=hook); tim[f'stream_{bud}'] = round(time.time() - t1, 1)
        G = groups_for(nT); assert len(G) == nT, ('section merged', len(G), nT)
        SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in SOFT}
        for q in qs:
            x = mcq(QF[q['id']]); LG[q['id']][f'none_{bud}'] = rnd(qa_read(cache, mp, x)[1])
            for k in SOFT: LG[q['id']][f'{k}_{bud}'] = rnd(qa_read(cache, mp, x, *SEC[k])[1])
        set_kv(cache, masked_kv(cache, lay))
        for q in qs:
            x = mcq(QF[q['id']]); LG[q['id']][f'masked_none_{bud}'] = rnd(qa_read(cache, mp, x)[1])
            for k in SOFT: LG[q['id']][f'masked_{k}_{bud}'] = rnd(qa_read(cache, mp, x, *SEC[k])[1])
        info[bud] = dict(G=len(G), section_entries=len(G) * GWS, over_budget=st['over_base_max'], per_layer=[dict(layer=li, prefix=lay[j]['P'], detail_store=lay[j]['old'], recent=lay[j]['rec']) for j, li in enumerate(FULL)])
        print('LAYOUT', s['target'], 'budget', bud, json.dumps(info[bud]), flush=True)
        del cache, RAW, SEC; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=q['id'], target=s['target'], stem=q.get('stem', s['target']), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], whole=QF[q['id']]['whole'], dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'], **BL[q['id']], lg=LG[q['id']]) for q in qs]
    vrow = dict(kind='stream', target=s['target'], partner=s['partner'], nC=nC, nT=nT, t_q=s['t_q'], pieces=len(s['pieces']), info={str(k): v for k, v in info.items()}, sec=tim, gpu=GPU, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    with open(f"{OUT}/{s['target']}.jsonl.tmp", 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f"{OUT}/{s['target']}.jsonl.tmp", f"{OUT}/{s['target']}.jsonl")
    print('STREAM', json.dumps(dict(vrow, n_mc=len(rows), right={k: sum(int(np.argmax(r['lg'][k]) == r['gt']) for r in rows) for k in (rows[0]['lg'] if rows else {})})), flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
todo = [s for j, s in enumerate(ST) if j % args.nparts == args.part and (not args.only or s['target'] in args.only.split(','))]
print('part', args.part, 'streams', len(todo), 'gpu', GPU, flush=True)
for s in todo:
    if not os.path.exists(f"{OUT}/{s['target']}.jsonl"): one(s)
print('ALL_DONE', flush=True)
