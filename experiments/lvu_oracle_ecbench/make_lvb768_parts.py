import json, collections
Q = [json.loads(l) for l in open('data/lvb_mcq76.jsonl')]; cnt = collections.Counter(q['video'] for q in Q)
vids = sorted(cnt, key=lambda v: -cnt[v]); P = [[] for _ in range(8)]; load = [0] * 8
for v in vids:
    i = load.index(min(load)); P[i].append(v); load[i] += cnt[v] + 5
for i, p in enumerate(P): json.dump(p, open(f'data/parts/lvb768_part_{i}.json', 'w'))
print('videos', len(vids), 'questions', len(Q), 'per part q', load)
