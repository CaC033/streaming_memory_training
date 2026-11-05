"""Analysis for lvb_capcheck.py (ms-57): evalkit on the complete lvb1114 set and on the pre-registered subset (evidence covers > 1 chunk)."""
import sys, os, json, numpy as np
sys.path.insert(0, '../tools'); from evalkit import Run
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; multi = []
for x in Q:
    a, b = sorted([float(x['a']), float(x['b'])]); ct = json.load(open(f"results/lvb_cap/{x['video']}.json"))['chunk_times']
    if len([k for k, (s, e) in enumerate(ct) if e > a and s < b]) > 1: multi.append(str(x['uid']))
p = 'data/qsets/lvb1114_multichunk.json'
if not os.path.exists(p): json.dump({'uids': multi, 'note': 'LVBench local 1114 q whose annotated evidence span overlaps more than one 16 s chunk'}, open(p, 'w'))
PC, UN, SP, S80 = 'per-chunk captions', 'union caption (covered chunks, not cut)', 'span caption (evidence only), same budget', 'span caption (evidence only), 80 tokens'
for qs in ['lvb1114', 'lvb1114_multichunk']:
    R = Run('results/lvb_capcheck', qs); print(f'\n=== {qs} ({R.N} q)')
    for c in R.conds: print(f'  {R.acc(c)}  {c}')
    R.diff(UN, PC, 'cutting: union caption - per-chunk captions (pre-registered on multichunk, need >= +0.02, CI > 0)')
    R.diff(SP, UN, 'cropping: span caption - union caption')
    R.diff(SP, S80, 'length: span same budget - span 80 tokens')
    R.diff(PC, 'question only', 'captions carry information: per-chunk captions - question only')
    R.diff('evidence clip as video', PC, 'video - per-chunk captions')
rows = [json.loads(l) for f in sorted(__import__('glob').glob('results/lvb_capcheck/p*.jsonl')) for l in open(f)]
print('\ngenerated tokens (mean) and share hitting the limit:', {k: (round(float(np.mean([r['gen'][k][0] for r in rows if k in r['gen']])), 1), round(float(np.mean([r['gen'][k][1] for r in rows if k in r['gen']])), 3)) for k in [UN, SP, S80]})
print('caption tokens per-chunk mean', round(float(np.mean([r['tokens']['per_chunk'] for r in rows])), 1), '| frames span / union', round(float(np.mean([r['n_frames'] for r in rows])), 1), round(float(np.mean([r['n_frames_union'] for r in rows])), 1))
