import glob, json, re, numpy as np, collections
Q = {q['uid']: q for q in map(json.loads, open('data/lvb_mcq76.jsonl'))}
R = [r for f in sorted(glob.glob('results/lvb768_9b/*.json')) for r in json.load(open(f))['results']]
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (5000, len(x))).mean(1); return round(x.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3), len(x)
pat = re.compile(r'\bhow many\b|\bhow much\b|\bnumber of\b|\bhow often\b|\bcount\b|\btimes\b', re.I)
cnt, rest = [], []
for r in R:
    q = Q[r['uid']]['question'].split('\n')[0]; ok = int(int(np.argmax(r['logprobs'])) == 'ABCD'.index(r['answer']))
    (cnt if pat.search(q) else rest).append((ok, q, r['qtype']))
print('counting-style questions:', ci([o for o, _, _ in cnt]), '| other questions:', ci([o for o, _, _ in rest]))
print('types of counting-style questions:', collections.Counter(t for _, _, ts in cnt for t in ts).most_common())
hm = [x for x in cnt if re.search(r'\bhow many\b', x[1], re.I)]
print('strict "how many":', ci([o for o, _, _ in hm]))
for o, q, _ in hm[:8]: print(' ', o, '|', q[:110])
