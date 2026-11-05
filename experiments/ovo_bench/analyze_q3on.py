
import json, glob, collections, random
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/'
Q = {}; V = {}
for a in (0, 1):
    for f in glob.glob(R + f'results/q3on/a{a}_p*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': Q.setdefault(a, {})[r['id']] = r
            else: V.setdefault(a, {})[r['video']] = r
B = collections.defaultdict(dict)
for f in glob.glob(R + 'results/lvb_s17/kf4_p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q' and r['reading'] in ('main', 'rec_m'): B[r['reading']][r['id']] = r
meta = {x['id']: x for x in map(json.loads, open(R + 'data/lvb_full_stream.jsonl'))}
AGG = {'event understanding', 'temporal grounding', 'summarization'}
TYPES = ['event understanding', 'temporal grounding', 'summarization', 'entity recognition', 'key information retrieval', 'reasoning']
print('questions: video-only', len(Q.get(0, {})), 'audio', len(Q.get(1, {})), '| videos', len(V.get(0, {})), len(V.get(1, {})), '| qwen3.5 main', len(B['main']), '+2K', len(B['rec_m']))
ids = sorted(set(Q.get(0, {})) & set(Q.get(1, {})) & set(B['main']) & set(B['rec_m']))
C = {'q3o_vis': Q.get(0, {}), 'q3o_av': Q.get(1, {}), 'q35_storeA': B['main'], 'q35_storeA_2Ktext': B['rec_m']}
def acc(k, sub): return 100 * sum(C[k][i]['correct'] for i in sub) / max(1, len(sub))
byv = collections.defaultdict(list)
for i in ids: byv[meta[i]['video_rel']].append(i)
def boot(d, sub, n=2000, seed=0):
    ss = set(sub); per = {}
    for v, q in byv.items():
        q = [i for i in q if i in ss]
        if q: per[v] = (sum(d[i] for i in q), len(q))
    vs = sorted(per); rng = random.Random(seed); out = []
    for _ in range(n):
        sm = [per[rng.choice(vs)] for _ in vs]; out.append(100 * sum(x for x, _ in sm) / sum(y for _, y in sm))
    out.sort(); return '%+.1f [%+.1f, %+.1f]' % (100 * sum(x for x, _ in per.values()) / sum(y for _, y in per.values()), out[int(.025 * n)], out[int(.975 * n)])
LONG = {v for v in byv if meta[byv[v][0]]['duration'] > 65536 / 13}
hasaud = {r['video'] for r in Q.get(1, {}).values() if r['audio']}
subs = [('all', ids), ('aggregation', [i for i in ids if meta[i]['task'] in AGG]), ('detail', [i for i in ids if meta[i]['task'] not in AGG])]
subs += [(t, [i for i in ids if meta[i]['task'] == t]) for t in TYPES]
subs += [('videos <= 5041 s', [i for i in ids if meta[i]['video_rel'] not in LONG]), ('videos > 5041 s (positions beyond 65,536)', [i for i in ids if meta[i]['video_rel'] in LONG])]
subs += [('videos with audio track', [i for i in ids if meta[i]['video_rel'] in hasaud]), ('videos without audio track', [i for i in ids if meta[i]['video_rel'] not in hasaud])]
print('\nscored on', len(ids), 'common questions')
print('| reading | n | Qwen3-Omni video only | Qwen3-Omni video+audio | Qwen3.5-9B store A | Qwen3.5-9B store A + 2K text | audio - video only | Qwen3-Omni video only - Qwen3.5 store A |')
for name, s in subs:
    dv = {i: C['q3o_av'][i]['correct'] - C['q3o_vis'][i]['correct'] for i in s}; dq = {i: C['q3o_vis'][i]['correct'] - C['q35_storeA'][i]['correct'] for i in s}
    print('| %s | %d | %.1f | %.1f | %.1f | %.1f | %s | %s |' % (name, len(s), acc('q3o_vis', s), acc('q3o_av', s), acc('q35_storeA', s), acc('q35_storeA_2Ktext', s), boot(dv, s), boot(dq, s)))
for a in (0, 1):
    vv = list(V.get(a, {}).values())
    if not vv: continue
    tt = sorted(r['total_s'] for r in vv); mp = sorted(r['max_pos'] for r in vv)
    print('\nsetting', ['video only', 'video+audio'][a], 'videos', len(vv), 'tokens median', sorted(r['tokens'] for r in vv)[len(vv)//2], 'max', max(r['tokens'] for r in vv),
          'audio tokens median', sorted(r['audio_tokens'] for r in vv)[len(vv)//2], '| max position median', mp[len(mp)//2], 'max', mp[-1], 'n>65536', sum(m > 65536 for m in mp),
          '| s/video median', tt[len(tt)//2], 'max', tt[-1], '| GPU-h (2 GPUs, excl. load)', round(2 * sum(tt) / 3600, 1), '| peak mem', max(max(r['mem_GB']) for r in vv))

