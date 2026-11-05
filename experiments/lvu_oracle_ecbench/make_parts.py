import json, os, glob, shutil
Q = [json.loads(l) for l in open('data/ec_count_q.jsonl')]
pilot = set(json.load(open('data/pilot22_qids.json')))
size = {os.path.basename(e['fn'])[:-4]: e['us'] for e in json.load(open('data/lvb_entries.json'))}
rest = [q for q in Q if q['qid'] not in pilot]
byv = {}
for q in rest: byv.setdefault(q['video'], []).append(q['qid'])
NP = 16
jobs = sorted(byv.items(), key=lambda kv: -size[kv[0]] * (len(kv[1]) + 0.5))   # cost ~ duration x (questions + one cache pass)
load = [0.0] * NP; parts = [[] for _ in range(NP)]
for v, qs in jobs:
    i = min(range(NP), key=lambda j: load[j]); parts[i].append((v, qs)); load[i] += size[v] * (len(qs) + 0.5)
os.makedirs('data/parts', exist_ok=True)
for i, p in enumerate(parts):
    json.dump([v for v, _ in p], open(f'data/parts/part_{i:02d}_videos.json', 'w'))
    json.dump([q for _, qs in p for q in qs], open(f'data/parts/part_{i:02d}_qids.json', 'w'))
json.dump(sorted({q['video'] for q in Q if q['qid'] in pilot}), open('data/parts/keep_cache_videos.json', 'w'))
json.dump([q['qid'] for q in Q], open('data/full326_qids.json', 'w'))
print('rest questions', len(rest), 'videos', len(byv), 'per part q', [sum(len(qs) for _, qs in p) for p in parts], 'load spread %.2f' % (max(load) / min(load)))
for d_src, d_dst in [('nonoracle_q35_9b', 'nonoracle_9b_full'), ('oracle_q35_9b', 'oracle_9b_full')]:
    os.makedirs(f'results/{d_dst}/raw', exist_ok=True); os.makedirs(f'results/{d_dst}/scores', exist_ok=True)
    n = 0
    for f in glob.glob(f'results/{d_src}/raw/*.json'):
        t = f'results/{d_dst}/raw/' + os.path.basename(f)
        if not os.path.exists(t): shutil.copy2(f, t); n += 1
    for f in glob.glob(f'results/{d_src}/scores/*.npz'):
        t = f'results/{d_dst}/scores/' + os.path.basename(f)
        if not os.path.exists(t): shutil.copy2(f, t)
    print('copied pilot results', d_src, '->', d_dst, n)

