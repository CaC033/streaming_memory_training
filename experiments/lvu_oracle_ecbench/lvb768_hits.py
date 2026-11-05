import glob, json, numpy as np
R = [r for f in sorted(glob.glob('results/lvb768_9b/*.json')) for r in json.load(open(f))['results']]
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (5000, len(x))).mean(1); return round(x.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3), len(x)
for r in R:
    r['correct'] = int(int(np.argmax(r['logprobs'])) == 'ABCD'.index(r['answer']))
    ts = (np.arange(768) + 0.5) * r['duration'] / 768; r['hits'] = int(((ts >= r['a']) & (ts <= r['b'])).sum())
print('frame spacing s: median', round(float(np.median([r['duration'] / 768 for r in R])), 1))
print('evidence hit by 0 sampled frames:', ci([r['correct'] for r in R if r['hits'] == 0]))
print('hit by 1-2 frames:', ci([r['correct'] for r in R if 1 <= r['hits'] <= 2]))
print('hit by 3-10 frames:', ci([r['correct'] for r in R if 3 <= r['hits'] <= 10]))
print('hit by >10 frames:', ci([r['correct'] for r in R if r['hits'] > 10]))
print('share of questions with 0 hits:', round(np.mean([r['hits'] == 0 for r in R]), 3))
for nm, sel in [('<45 min', lambda r: r['duration'] < 2700), ('>75 min', lambda r: r['duration'] >= 4500)]:
    s = [r for r in R if sel(r)]
    print(nm, 'all', ci([r['correct'] for r in s]), '| evidence hit (>=1 frame)', ci([r['correct'] for r in s if r['hits'] >= 1]), '| 0 hits share', round(np.mean([r['hits'] == 0 for r in s]), 3))
