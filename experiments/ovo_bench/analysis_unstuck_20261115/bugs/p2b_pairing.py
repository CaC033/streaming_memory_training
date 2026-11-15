
import json, numpy as np, collections, os, random
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return np.concatenate([tiles(pc) for pc in s['pieces']])
def seg_stem(s):   # stem of every stream segment
    out = []
    for pc in s['pieces']: out += [pc['stem']] * pc['nseg']
    return out
def evsel(ix, maxseg=8):
    ix = list(ix); return ix if len(ix) <= maxseg else [ix[int(round(u))] for u in np.linspace(0, len(ix) - 1, maxseg)]
cosr = lambda a, b: float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
# ---------------- validation (m117.val_items)
seen = {}
for t in PK:
    for q in BYV[t]['qs']:
        if q['fmt'] != 'mc': continue
        if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (t, q)
st = collections.Counter(); cs = []; bad_ev = []; exp_mis = 0; detail = []
for i in sorted(seen):
    t, q = seen[i]; s = BYV[t]; p = BYV[s['partner']]; W = W_of(s); Wp = W_of(p); nT = len(W); assert nT == s['nT']
    ss, ps = seg_stem(s), seg_stem(p); stem = q.get('stem', t); ix = evsel(sorted(set(int(e) for e in q['ev_segs']))); io = [min(int(u * len(Wp) / nT), len(Wp) - 1) for u in ix]
    st['questions'] += 1; st['ev_seg_not_in_question_video'] += int(any(ss[u] != stem for u in ix)); st['other_seg_same_video_as_question'] += int(any(ps[u] == stem for u in io))
    st['question_video_anywhere_in_partner_stream'] += int(stem in ps); st['partner_shares_any_video_with_stream'] += int(bool(set(ss) & set(ps))); st['other_seg_video_also_in_own_stream'] += int(any(ps[u] in set(ss) for u in io))
    st['len_partner_ne_nT'] += int(len(Wp) != nT); st['is_target0'] += int(q.get('is_target', 1) != 1)
    cs += [cosr(W[a], Wp[b]) for a, b in zip(ix, io)]
    # expected evidence segments from the question's evidence seconds: stream second = off + ev - la; segment = 30-s tile index from kends
    pcs = [pc for pc in s['pieces'] if pc['stem'] == stem]
    if len(pcs) == 1 and QF[i].get('ev'):
        pc = pcs[0]; a = pc['off'] + QF[i]['ev'][0] - pc['la']; b = pc['off'] + QF[i]['ev'][1] - pc['la']; ke = np.array(s['kends']); ks = np.concatenate([[0], ke[:-1] + 1])
        exp = [int(j) for j in range(len(ke)) if ks[j] < b and ke[j] + 1 > a]
        if sorted(set(q['ev_segs'])) != exp: exp_mis += 1; detail.append((i, q['ev_segs'], exp, QF[i]['ev'], pc['off'], pc['la'], pc['lb']))
    else: st['no_single_piece_or_no_ev'] += 1
print('VAL 209:', dict(st)); print('  cos(WeMM own evidence seg, mapped other seg): mean %.3f  min %.3f  max %.3f  n %d;  pairs with cos > 0.95: %d' % (np.mean(cs), np.min(cs), np.max(cs), len(cs), sum(c > 0.95 for c in cs)))
print('  ev_segs differ from segments overlapping the evidence seconds:', exp_mis, 'examples', detail[:4])
ke = np.array(BYV[PK[0]]['kends']); print('  kends example', ke[:6].tolist(), '... nC', BYV[PK[0]]['nC'], 'nT', BYV[PK[0]]['nT'])
VAL_STEMS = {pc['stem'] for s in VS for pc in s['pieces']} | {seen[i][1].get('stem', seen[i][0]) for i in seen}
# ---------------- training (m118.train_items / batch)
TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); seenT = {}; STW = {}
for si, s in enumerate(TS):
    for pc in s['pieces']: STW.setdefault(pc['stem'], 0); STW[pc['stem']] = max(STW[pc['stem']], pc['nseg'])
    for q in s['qs']:
        if q['fmt'] != 'mc': continue
        if q['id'] not in seenT or (q.get('is_target', 1) == 1 and seenT[q['id']][1].get('is_target', 1) != 1): seenT[q['id']] = (si, q)
tr_stems = {q.get('stem', TS[si]['target']) for si, q in seenT.values()}; tc = collections.Counter(); mis = 0
for i, (si, q) in seenT.items():
    s = TS[si]; ss = seg_stem(s); stem = q.get('stem', s['target']); ix = sorted(set(q['ev_segs'])); tc['q'] += 1; tc['ev_seg_not_in_question_video'] += int(any(ss[u] != stem for u in ix)); tc['split_not_train'] += int(QF[i].get('split') != 'train')
    pcs = [pc for pc in s['pieces'] if pc['stem'] == stem]
    if len(pcs) == 1 and QF[i].get('ev'):
        pc = pcs[0]; a = pc['off'] + QF[i]['ev'][0] - pc['la']; b = pc['off'] + QF[i]['ev'][1] - pc['la']; ke = np.array(s['kends']); ks = np.concatenate([[0], ke[:-1] + 1]); exp = [int(j) for j in range(len(ke)) if ks[j] < b and ke[j] + 1 > a]; mis += int(ix != exp)
print('TRAIN:', dict(tc), '| ev_segs != overlap rule:', mis, '| train streams', len(TS), 'pool videos', len(STW), 'question videos', len(tr_stems))
print('LEAK train vs val (by video stem): pool videos in val set', len(set(STW) & VAL_STEMS), '| question videos in val set', len(tr_stems & VAL_STEMS), '| train question ids in val', len(set(seenT) & set(seen)), '| QF split of val questions', collections.Counter(QF[i].get('split') for i in seen))
allval_q = {q['id'] for s in VS for q in s['qs']}; print('  train question ids in ANY val stream (178 streams):', len(set(seenT) & allval_q), '| val-stream piece videos (all 178) in train pool:', len({pc['stem'] for s in VS for pc in s['pieces']} & set(STW)))
# ---------------- LVBench (m117.lvb_items)
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}; VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; TL = f'{B}/results/r101/r83v/v'
x0 = QALL[sorted(i for i in QALL if QALL[i]['video_rel'] == VALL[0])[0]]; print('LVB question fields:', {k: (v if not isinstance(v, (str, list)) or len(str(v)) < 60 else str(v)[:60]) for k, v in x0.items()})
print('LVB videos', len(VALL), 'distinct', len(set(VALL))); lc = collections.Counter(); cs = []; nev = collections.Counter(); wid = []
for v in VALL:
    z = np.load(f'{TL}/{v}.npz'); sp = np.array(z['tiles'], float); W = z['tile'].astype(np.float32); u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    qs = sorted(i for i in QALL if QALL[i]['video_rel'] == v); rt = max(float(QALL[i]['realtime']) for i in qs); lc['videos'] += 1; lc['other_is_same_video'] += int(u == v)
    lc['tile_span_not_30s'] += int(((sp[:, 1] - sp[:, 0]) != 30).sum() > 1); lc['tiles_end_gt_stream_end'] += int(sp[-1, 1] > rt + 1)
    for i in qs:
        x = QALL[i]; ea, eb = float(x['ev_a']), float(x['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]; lc['q'] += 1
        lc['fallback_nearest'] += int(len(hit) == 0); lc['ev_b_after_stream_end'] += int(eb > sp[-1, 1]); lc['ev_a_ge_ev_b'] += int(ea >= eb); lc['ev_after_question_time'] += int(ea > float(x['realtime']))
        if len(hit) == 0: hit = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))]
        nev[min(len(hit), 9)] += 1; ix = evsel([int(h) for h in hit]); io = [min(int(t * len(Wu) / len(W)), len(Wu) - 1) for t in ix]; cs += [cosr(W[a], Wu[b]) for a, b in zip(ix, io)]; wid.append(eb - ea)
        # the strict-vs-inclusive boundary: rule uses start <= ev_b (inclusive) -> a segment that only touches ev_b is included
        lc['extra_seg_from_inclusive_end'] += int(len(np.where((sp[:, 0] < eb) & (sp[:, 1] > ea))[0]) < len(np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]))
print('LVB:', dict(lc)); print('  evidence segments per question (9 = 9+):', dict(sorted(nev.items())), '| evidence width s: median %.0f max %.0f' % (np.median(wid), np.max(wid)))
print('  cos(own evidence seg, mapped other-video seg): mean %.3f min %.3f max %.3f' % (np.mean(cs), np.min(cs), np.max(cs)))
print('  LVB videos in any VideoMarathon/Vript training file names:', len(set(VALL) & set(STW)), '| example video ids', VALL[:3])
