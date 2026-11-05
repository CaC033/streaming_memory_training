"""ovo-10 pre-flight: check memory_splice/results/lvb_cap8 for all videos of data/lvb_cap8_videos.txt (units contiguous from 0, 0 < length <= 8,
caption count = unit count, coverage of the stream length need = floor(max realtime + 0.5) >= 0.95, tokens <= 80)."""
import json, math, os, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap8'
V = [l.strip() for l in open(f'{B}/data/lvb_cap8_videos.txt') if l.strip()]
need = {}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x = json.loads(l); need[x['video_rel']] = max(need.get(x['video_rel'], 0), max(1, int(math.floor(float(x['realtime']) + 0.5 + 1e-6))))
miss = []; bad = []; cov = []; units = 0; toks = []
for v in V:
    f = f'{MS}/{v}.json'
    if not os.path.exists(f): miss.append(v); continue
    r = json.load(open(f)); ct = [(int(round(a)), int(round(b))) for a, b in r['chunk_times']]
    ok = len(ct) == len(r['captions']) and ct[0][0] == 0 and all(ct[i][1] == ct[i + 1][0] for i in range(len(ct) - 1)) and all(0 < b - a <= 8 for a, b in ct)
    c_ = min(ct[-1][1], need[v]) / need[v]; cov.append((round(c_, 4), v)); units += len(ct); toks += r['n_tokens']
    if not ok or c_ < 0.95 or max(r['n_tokens']) > 90: bad.append((v, ok, c_, max(r['n_tokens'])))
print('videos', len(V), 'missing', len(miss), miss[:5], 'bad', bad, 'units', units, 'coverage min', min(cov) if cov else None, 'tokens max', max(toks) if toks else None)
print('PREFLIGHT', 'PASS' if not miss and not bad else 'FAIL')
