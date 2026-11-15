
import json, glob, os, numpy as np, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results'
# ---------------- A. in-system positions (ovo-123 video rows)
VR = [r for f in sorted(glob.glob(f'{R}/r123/lvb/*.jsonl')) for r in map(json.loads, open(f)) if r.get('kind') == 'video']
print('A. ovo-123 videos', len(VR), '| stream prefix P', sorted({v['P'] for v in VR}), '| offline QMP', sorted({v['QMP'] for v in VR}))
print('   question position mp: min %d median %d max %d' % (min(v['mp'] for v in VR), np.median([v['mp'] for v in VR]), max(v['mp'] for v in VR)))
print('   segments nT: min %d max %d | groups: %s | chunks nC min %d max %d' % (min(v['nT'] for v in VR), max(v['nT'] for v in VR), sorted({v['G'] for v in VR}), min(v['nC'] for v in VR), max(v['nC'] for v in VR)))
sp = [(v['TPOS_first_last'][1] - v['TPOS_first_last'][0]) / max(1, v['nT'] - 1) for v in VR]; print('   positions between consecutive segment writes: min %.0f median %.0f max %.0f' % (min(sp), np.median(sp), max(sp)))
print('   first segment position: min %d max %d | question - last segment: min %d max %d | question - first segment: max %d' % (min(v['TPOS_first_last'][0] for v in VR), max(v['TPOS_first_last'][0] for v in VR), min(v['mp'] - v['TPOS_first_last'][1] for v in VR), max(v['mp'] - v['TPOS_first_last'][1] for v in VR), max(v['mp'] - v['TPOS_first_last'][0] for v in VR)))
gs = [v['nT'] / v['G'] for v in VR]; print('   mean segments per merged group: min %.1f median %.1f max %.1f -> position spread inside one merged group ~ (group size - 1) x spacing: median %.0f' % (min(gs), np.median(gs), max(gs), np.median([(g - 1) * s for g, s in zip(gs, sp)])))
print('   detail-store / recent-window entries per layer (first video):', VR[0]['lay'])
print('   offline: training positions <= QMP + 10*142 + question = about', 14 + 1430, '(ovo-121 random distance); ovo-118 <= QMP + 80')
# attention split (ordinary softmax, own, order 0)
Q = [r for f in sorted(glob.glob(f'{R}/r123/lvb/*.jsonl')) for r in map(json.loads, open(f)) if r.get('kind') == 'q']
for w in ('W1', 'W2'):
    for li in ('3', '7', '11', '15', '19', '23'):
        a = np.array([r['att'][w][li] for r in Q if w in r['att']]); m = a.mean(0); print(f'   attention {w} layer {li}: prefix {m[0]:.3f} detail {m[1]:.3f} recent {m[2]:.3f} section {m[3]:.3f} question {m[4]:.3f} | evidence-group share / uniform {m[5]:.2f}')
Qb = [r for f in sorted(glob.glob(f'{R}/r123/lvb_b/*.jsonl')) for r in map(json.loads, open(f)) if r.get('kind') == 'q']
for li in ('3', '7', '11', '15', '19', '23'):
    a0 = np.array([r['att']['r0'][li] for r in Qb]).mean(0); print(f'   attention r0 (no section) layer {li}: prefix {a0[0]:.3f} detail {a0[1]:.3f} recent {a0[2]:.3f} question {a0[4]:.3f}')
# ---------------- E. leakage: stage-1 caption data (Vript) vs evaluation sets
S = json.load(open(f'{B}/data/vript/streams.json')); print('E. Vript streams', len(S), 'keys', sorted(S[0]), '| splits', dict(collections.Counter(o['split'] for o in S)))
vid = lambda o: {sg['video'] for sg in o['segs']}; TRV = set().union(*[vid(o) for o in S if o['split'] == 'train']); VAV = set().union(*[vid(o) for o in S if o['split'] == 'val'])
print('   Vript source videos: train', len(TRV), 'val', len(VAV), 'overlap', len(TRV & VAV), '| example ids', sorted(TRV)[:3])
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); vstem = {pc['stem'] for s in VS for pc in s['pieces']}
base = lambda s: s[2:] if s.startswith('v_') else s
vr = {base(x.split('/')[-1].split('.')[0]) for x in TRV | VAV}; vr_raw = {x for x in TRV | VAV}
print('   LVBench 20 videos in Vript (train or val):', len(set(VALL) & vr), len({v for v in VALL if any(v in x for x in vr_raw)}), '| VideoMarathon validation videos (178 streams) in Vript:', len({base(s) for s in vstem} & vr), len({s for s in vstem if any(base(s) in x for x in vr_raw)}))
TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); tstem = {pc['stem'] for s in TS for pc in s['pieces']}
print('   VideoMarathon train pool videos in LVBench list:', len({base(s) for s in tstem} & set(VALL)), '| in Vript val:', len({s for s in tstem if any(base(s) in x for x in VAV)}), '| sources of train pieces', dict(collections.Counter(pc['source'] for s in TS for pc in s['pieces'])), '| val pieces', dict(collections.Counter(pc['source'] for s in VS for pc in s['pieces'])))
# m104h validation "other": next item of another stream - may share a source video?
by = {o['stream']: vid(o) for o in S}; print('   Vript val streams', sum(o['split'] == 'val' for o in S), '| val streams sharing a source video with another val stream:', sum(any(by[o['stream']] & by[p['stream']] for p in S if p['split'] == 'val' and p['stream'] != o['stream']) for o in S if o['split'] == 'val'))
# ---------------- F. stage-1 training log
V = [json.loads(l) for l in open(f'{R}/r104/warm/val.jsonl')]; print('F. ovo-104 stage-1 validation points:', [(v['tag'], round(v['ce_own'], 3), round(v['ce_other'], 3), round(v['ce_none'], 3), v['own_lt_other']) for v in V][:12])
print('   vis_rms.json', json.load(open(f'{R}/r104/warm/vis_rms.json')))
