"""ovo-111 streams ("ask within 51 segments"). One stream per target video (data/vmt/sel.json, role target): fillers before + target + fillers after,
question time t_q = end of the stream. Lengths in 30-s segments: the target takes ceil(nC/30); R = 51 - that; after-filler segments A ~ uniform{0..R},
then before-filler segments ~ uniform{0..R-A}. A filler run of k segments = random videos of the same split's filler pool (not the target, no repeat in a
stream), each whole if it fits, the last one cut to the segments left (la = 0, lb = segments*30, so its 30-s segments are its first ones). So the section
never fills (<= 51 segments, nothing merged) and the evidence segment(s) stay as written. Questions = all multiple-choice questions of the target (qa_final has no open questions), kept
only if the correct option's best cosine over the stream's segments (WeMM-2B, question+option text as ovo-101) >= every wrong option's best cosine.
Distance = t_q - (target offset + evidence end). Evidence segments = stream segments overlapping [offset+ev_a, offset+ev_b]; relative position = mean
index / number of segments. Pairing for the 'other' read: streams sorted by segment count, neighbours. -> data/vmt/streams_{train,val}.json."""
import json, os, random, collections, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--splits', default='train,val'); ap.add_argument('--targets', default='sel'); ap.add_argument('--pos', default='fillers'); ap.add_argument('--tag', default=''); ap.add_argument('--askall', type=int, default=0); ap.add_argument('--extra', type=int, default=0)
args = ap.parse_args()
# --askall 1 (lead 2026-11-13): every video of the stream is asked, not only the target: a question of a piece is kept when its evidence lies inside the
#   part of that video in the stream (la <= ev_a, ev_b <= lb); same ambiguity filter over all segments before t_q.
# --targets sel: targets of data/vmt/sel.json; eligible: every video of the split with a transcode, nC <= 1500 s, >= 3 multiple-choice questions (filler
#   pool = every other encoded video of the split). --pos fillers: after-filler ~ U{0..R}, before-filler ~ U{0..R-A} (as first built);
#   --pos uniform (lead 2026-11-13, for training): 51 segments; u ~ U(0,1); a random multiple-choice question of the target is the anchor and its evidence
#   segment is put at index round(u * 50) (before-filler = that index - the evidence's segment index inside the target, clipped to [0, 51 - target]).
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; SEL = json.load(open(f'{D}/data/vmt/sel.json')); QF = json.load(open(f'{D}/data/vmt/qa_final.json'))
if args.targets == 'eligible':
    nmc = collections.Counter(x['stem'] for x in QF); info = {x['stem']: x for x in QF}
    have = lambda s, src: os.path.exists(f'{D}/results/r106/tiles/{s}.npz' if src == 'Panda-70M' else f'{D}/results/r111/tiles/{s}.npz')
    SEL = [dict(stem=s, path=x['path'], split=x['split'], role='target' if (x['nC'] <= 1500 and nmc[s] >= 3) else 'filler', source=x['source'], nC=x['nC'], n_mc=nmc[s]) for s, x in info.items() if have(s, x['source'])]
# --extra N (lead 2026-11-13, training 400 streams): with --targets sel, build streams ONLY for N more targets = encoded videos of the split
#   (sel targets or fillers) with nC <= 1500 s and >= 3 multiple-choice questions that are not sel targets (random.Random(2222) sample);
#   filler pool = every other encoded video of the split in sel.json; same stream rule.
if args.extra:
    nmc = collections.Counter(x['stem'] for x in QF if x['fmt'] == 'mc'); TG0 = {x['stem'] for x in SEL if x['role'] == 'target'}
    for x in SEL: x['role'] = 'filler'
    ext = sorted([x for x in SEL if x['stem'] not in TG0 and x['nC'] <= 1500 and nmc[x['stem']] >= 3], key=lambda x: x['stem'])
    print('EXTRA_ELIGIBLE', {sp: sum(x['split'] == sp for x in ext) for sp in ('train', 'val')})
    pick = set()
    for sp in args.splits.split(','):
        e = [x for x in ext if x['split'] == sp]; pick |= {x['stem'] for x in random.Random(2222).sample(e, min(args.extra, len(e)))}
    for x in SEL:
        if x['stem'] in pick: x['role'] = 'target'
QV = collections.defaultdict(list)
for x in QF: QV[x['stem']].append(x)
def tiles(stem, src): z = np.load(f'{D}/results/r106/tiles/{stem}.npz' if src == 'Panda-70M' else f'{D}/results/r111/tiles/{stem}.npz'); return z['tile'].astype(np.float32)
nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); BINS = [(0, 120), (120, 300), (300, 600), (600, 1531)]; BN = ['0–2 分钟', '2–5 分钟', '5–10 分钟', '10–25.5 分钟']
for spl in args.splits.split(','):
    tg = [x for x in SEL if x['split'] == spl and x['role'] == 'target']; rng = random.Random(1111 + (spl == 'val') + 10 * (args.pos == 'uniform'))
    pool_all = [x for x in SEL if x['split'] == spl and (x['role'] == 'filler' or args.targets == 'eligible' or args.extra)]
    streams = []; stat = collections.Counter()
    for t in tg:
        nt = -(-t['nC'] // 30); Rm = 51 - nt; used = {t['stem']}; pool = [p for p in pool_all if p['stem'] != t['stem']]; anchor = None
        if args.pos == 'uniform':
            mcs = [x for x in QV[t['stem']] if x['fmt'] == 'mc']; anchor = rng.choice(mcs); e_in = min(nt - 1, int(anchor['ev'][1] - 1e-6) // 30); u = rng.random()
            Bf = int(min(max(round(u * 50) - e_in, 0), Rm)); A = Rm - Bf
        else: A = rng.randint(0, Rm); Bf = rng.randint(0, Rm - A)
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
            pc['off'] = off; w = tiles(pc['stem'], pc['source'])[:pc['nseg']]; W.append(w)
            kends += [off + min(30 * (i + 1), pc['lb']) - 1 for i in range(pc['nseg'])]; off += pc['lb']
        W = nrm(np.concatenate(W)); nT = len(kends); assert nT <= 51, nT; tq = off; T0 = [pc for pc in pieces if pc.get('target')][0]['off']
        seg_a = np.array([0] + [k + 1 for k in kends[:-1]]); seg_b = np.array(kends) + 1
        qs = []
        for pc in (pieces if args.askall else [pc for pc in pieces if pc.get('target')]):
            fx = f"{D}/results/r111/text/{pc['stem']}.npz"
            if not os.path.exists(fx): continue
            txt = np.load(fx); tix = {i: j for j, i in enumerate(txt['ids'])}; offs = np.concatenate([[0], np.cumsum(txt['nopt'])])
            for x in QV[pc['stem']]:
                if x['ev'][0] < pc['la'] or x['ev'][1] > pc['lb']: stat['outside_kept_part'] += 1; continue
                a, b = pc['off'] + x['ev'][0] - pc['la'], pc['off'] + x['ev'][1] - pc['la']; hit = np.where((seg_a < b) & (seg_b > a))[0]
                r = dict(id=x['id'], stem=pc['stem'], is_target=int(bool(pc.get('target'))), fmt=x['fmt'], whole=x['whole'], dist=tq - b, ev_segs=hit.tolist(), relpos=float(hit.mean() / max(1, nT - 1)) if len(hit) else None)
                j = tix[x['id']]; O = nrm(txt['tqo'][offs[j]:offs[j + 1]].astype(np.float32)); best = (W @ O.T).max(0)
                stat['mc_total'] += 1; stat['whole_total'] += x['whole']
                if best[x['gt']] < np.delete(best, x['gt']).max(): stat['mc_dropped_ambiguous'] += 1; stat['whole_dropped_ambiguous'] += x['whole']; continue
                stat['mc_kept'] += 1; stat['whole_kept'] += x['whole']; stat['kept_from_target' if r['is_target'] else 'kept_from_fillers'] += 1
                qs.append(r)
        streams.append(dict(target=t['stem'], source=t['source'], pieces=pieces, nC=off, nT=nT, kends=kends, t_q=tq, target_off=T0, qs=qs, anchor=anchor['id'] if anchor else None, u=u if anchor else None))
    streams.sort(key=lambda s: (s['nT'], s['target']))
    for i in range(0, len(streams) - 1, 2): streams[i]['partner'] = streams[i + 1]['target']; streams[i + 1]['partner'] = streams[i]['target']
    if len(streams) % 2: streams[-1]['partner'] = streams[0]['target']
    json.dump(streams, open(f'{D}/data/vmt/streams_{spl}{args.tag}.json', 'w'))
    Q = [q for s in streams for q in s['qs']]; mcq = [q for q in Q if q['fmt'] == 'mc']
    print('STREAMS', spl + args.tag, 'streams', len(streams), dict(stat), 'segments mean', round(np.mean([s['nT'] for s in streams]), 1), 'min', min(s['nT'] for s in streams), 'max', max(s['nT'] for s in streams),
          'fillers per stream mean', round(np.mean([len(s['pieces']) - 1 for s in streams]), 2), 'stream minutes mean', round(np.mean([s['nC'] for s in streams]) / 60, 1))
    print('KEEP_RATE', spl + args.tag, 'all mc', round(stat['mc_kept'] / max(1, stat['mc_total']), 3), 'whole-clip', round(stat['whole_kept'] / max(1, stat['whole_total']), 3), 'other', round((stat['mc_kept'] - stat['whole_kept']) / max(1, stat['mc_total'] - stat['whole_total']), 3))
    print('DIST', spl + args.tag, 'multiple choice', {BN[i]: sum(lo <= q['dist'] < hi for q in mcq) for i, (lo, hi) in enumerate(BINS)}, 'all', {BN[i]: sum(lo <= q['dist'] < hi for q in Q) for i, (lo, hi) in enumerate(BINS)})
    print('PER_STREAM', spl + args.tag, 'questions per stream mean', round(len(mcq) / len(streams), 2), 'quartiles', [int(np.percentile([len(s['qs']) for s in streams], p)) for p in (25, 50, 75)], 'whole-clip kept', sum(q['whole'] for q in mcq))
    rp = [q['relpos'] for q in mcq if q['relpos'] is not None]
    print('RELPOS', spl + args.tag, 'multiple choice', {f'{a:.2f}-{a + 0.2:.2f}': int(sum(a <= p < a + 0.2 or (a >= 0.8 and p == 1.0) for p in rp)) for a in np.arange(0, 1.0, 0.2)}, 'evidence segments per question mean', round(np.mean([len(q['ev_segs']) for q in mcq]), 2))
