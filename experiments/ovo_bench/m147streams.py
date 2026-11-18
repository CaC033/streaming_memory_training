"""ovo-147 streams = m133streams.py verbatim except: videos results/r147/data/sel147.json, questions results/r147/data/qa147.json,
tiles / texts results/r147/{tiles,text}, output results/r147/data/streams_train147.json, rng seed 1471 (pool = the ovo-147 new videos only).
Original m133streams docstring follows."""
"""ovo-133 streams for the 1,384 newly encoded ActivityNet / YouCook2 training videos (results/r147/data/sel147.json). Rule = vmt/vmt_streams.py with
--splits train --askall 1 --pos fillers (the setting of data/vmt/streams_train_askall.json), unchanged: one stream per target video (nC <= 1500 s,
>= 3 multiple-choice questions); target takes ceil(nC/30) segments, R = 51 - that, after-filler A ~ U{0..R}, before-filler ~ U{0..R-A}; filler runs
= random videos of the pool (not the target, no repeat inside a stream), each whole if it fits, the last one cut. Every video of the stream is asked
(askall): a question of a piece is kept when its evidence lies inside that piece's kept part, and only if the correct option's best WeMM cosine over
ALL segments of the stream >= every wrong option's best cosine (question+option text, ovo-101 template). Only differences: the pool is the new
videos only (so no question of the old 686 training videos is asked again), tiles / texts come from results/r147/{tiles,text}, rng seed 1333.
Output results/r147/data/streams_train147.json."""
import json, os, random, collections, numpy as np
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; SEL = json.load(open(f'{D}/results/r147/data/sel147.json')); QF = json.load(open(f'{D}/results/r147/data/qa147.json'))
QV = collections.defaultdict(list)
for x in QF: QV[x['stem']].append(x)
miss = [x['stem'] for x in SEL if not (os.path.exists(f"{D}/results/r147/tiles/{x['stem']}.npz") and os.path.exists(f"{D}/results/r147/text/{x['stem']}.npz"))]
print('videos', len(SEL), 'missing tiles/text', len(miss), miss[:5]); SEL = [x for x in SEL if x['stem'] not in set(miss)]
def tiles(stem, src): z = np.load(f'{D}/results/r147/tiles/{stem}.npz'); return z['tile'].astype(np.float32)
nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
tg = [x for x in SEL if x['role'] == 'target']; rng = random.Random(1471); pool_all = list(SEL)
streams = []; stat = collections.Counter()
for t in tg:
    nt = -(-t['nC'] // 30); Rm = 51 - nt; used = {t['stem']}; pool = [p for p in pool_all if p['stem'] != t['stem']]
    A = rng.randint(0, Rm); Bf = rng.randint(0, Rm - A)
    def fill(k):
        out = []
        while k > 0:
            c = [p for p in pool if p['stem'] not in used]; p = rng.choice(c); used.add(p['stem']); ns = -(-p['nC'] // 30)
            if ns <= k: out.append(dict(stem=p['stem'], source=p['source'], la=0, lb=p['nC'], nseg=ns)); k -= ns
            else: out.append(dict(stem=p['stem'], source=p['source'], la=0, lb=30 * k, nseg=k)); k = 0
        return out
    pieces = fill(Bf) + [dict(stem=t['stem'], source=t['source'], la=0, lb=t['nC'], nseg=nt, target=True)] + fill(A)
    off = 0; W = []; kends = []
    for pc in pieces:
        pc['off'] = off; w = tiles(pc['stem'], pc['source'])[:pc['nseg']]; assert len(w) == pc['nseg'], (pc, len(w)); W.append(w)
        kends += [off + min(30 * (i + 1), pc['lb']) - 1 for i in range(pc['nseg'])]; off += pc['lb']
    W = nrm(np.concatenate(W)); nT = len(kends); assert nT <= 51, nT; tq = off; T0 = [pc for pc in pieces if pc.get('target')][0]['off']
    seg_a = np.array([0] + [k + 1 for k in kends[:-1]]); seg_b = np.array(kends) + 1
    qs = []
    for pc in pieces:
        txt = np.load(f"{D}/results/r147/text/{pc['stem']}.npz"); tix = {i: j for j, i in enumerate(txt['ids'])}; offs = np.concatenate([[0], np.cumsum(txt['nopt'])])
        for x in QV[pc['stem']]:
            if x['ev'][0] < pc['la'] or x['ev'][1] > pc['lb']: stat['outside_kept_part'] += 1; continue
            a, b = pc['off'] + x['ev'][0] - pc['la'], pc['off'] + x['ev'][1] - pc['la']; hit = np.where((seg_a < b) & (seg_b > a))[0]
            r = dict(id=x['id'], stem=pc['stem'], is_target=int(bool(pc.get('target'))), fmt=x['fmt'], whole=x['whole'], dist=tq - b, ev_segs=hit.tolist(), relpos=float(hit.mean() / max(1, nT - 1)) if len(hit) else None)
            j = tix[x['id']]; O = nrm(txt['tqo'][offs[j]:offs[j + 1]].astype(np.float32)); best = (W @ O.T).max(0)
            stat['mc_total'] += 1; stat['whole_total'] += x['whole']
            if best[x['gt']] < np.delete(best, x['gt']).max(): stat['mc_dropped_ambiguous'] += 1; stat['whole_dropped_ambiguous'] += x['whole']; continue
            stat['mc_kept'] += 1; stat['whole_kept'] += x['whole']; stat['kept_from_target' if r['is_target'] else 'kept_from_fillers'] += 1
            qs.append(r)
    streams.append(dict(target=t['stem'], source=t['source'], pieces=pieces, nC=off, nT=nT, kends=kends, t_q=tq, target_off=T0, qs=qs, anchor=None, u=None))
streams.sort(key=lambda s: (s['nT'], s['target']))
for i in range(0, len(streams) - 1, 2): streams[i]['partner'] = streams[i + 1]['target']; streams[i + 1]['partner'] = streams[i]['target']
if len(streams) % 2: streams[-1]['partner'] = streams[0]['target']
json.dump(streams, open(f'{D}/results/r147/data/streams_train147.json', 'w'))
ids = {}; 
for s in streams:
    for q in s['qs']:
        if q['id'] not in ids or (q['is_target'] == 1 and ids[q['id']] != 1): ids[q['id']] = q['is_target']
asked = {pc['stem'] for s in streams for pc in s['pieces']}
print('STREAMS', len(streams), dict(stat), 'segments mean', round(np.mean([s['nT'] for s in streams]), 1), 'videos in streams', len(asked), 'of', len(SEL))
print('UNIQUE_MC_KEPT', len(ids), 'by source', dict(collections.Counter(next(x['source'] for x in QV[q_stem]) for q_stem in [q['stem'] for s in streams for q in s['qs'] if ids.get(q['id']) is not None and (ids.pop(q['id']) is not None)])))

