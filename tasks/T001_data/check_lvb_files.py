"""T001 step: check that tasks/T001_data/lvb_full_stream.jsonl matches the LVBench metadata (HF lmms-lab/LVBench,
data/train-00000-of-00001.parquet) and the local videos. Usage:
  python check_lvb_files.py <lvb_full_stream.jsonl> <metadata parquet> [<LVBENCH_DIR with <video_rel>.mp4>]
Prints the counts and every mismatch; exit code 1 if anything differs."""
import sys, json, re, collections
import pandas as pd
Q = [json.loads(l) for l in open(sys.argv[1])]; M = pd.read_parquet(sys.argv[2]); VD = sys.argv[3] if len(sys.argv) > 3 else None
bad = []
print('questions', len(Q), 'videos', len({q['video_rel'] for q in Q}), '| metadata rows', len(M), 'videos', M['key'].nunique())
if len(Q) != 1549 or len({q['video_rel'] for q in Q}) != 103: bad.append('counts')
meta = {int(r['uid']): r for _, r in M.iterrows()}
def mmss(s):
    p = [int(x) for x in s.split(':')]; return sum(v * 60 ** (len(p) - 1 - i) for i, v in enumerate(p))
for q in Q:
    r = meta.get(int(q['id']))
    if r is None: bad.append(('missing in metadata', q['id'])); continue
    stem, *opts = re.split(r'\n\([A-D]\) ', r['question'])
    if r['key'] != q['video_rel']: bad.append(('video', q['id']))
    if stem.strip() != q['question'].strip(): bad.append(('question', q['id']))
    if [o.strip() for o in opts] != [o.strip() for o in q['options']]: bad.append(('options', q['id']))
    if 'ABCD'.index(r['answer'].strip()[0]) != q['gt']: bad.append(('answer', q['id']))
    if q['task'] not in list(r['question_type']): bad.append(('task', q['id'], q['task'], list(r['question_type'])))
    tr = r['time_reference']
    if tr and '-' in tr and q.get('ev_a') is not None:
        a, b = [mmss(x.strip()) for x in tr.split('-')[:2]]
        if (a, b) != (q['ev_a'], q['ev_b']): bad.append(('evidence', q['id'], tr, q['ev_a'], q['ev_b']))
print('per task', dict(collections.Counter(q['task'] for q in Q).most_common()))
if VD:
    from decord import VideoReader, cpu
    dur = {}
    for v in sorted({q['video_rel'] for q in Q}):
        vr = VideoReader(f'{VD}/{v}.mp4', ctx=cpu(0)); dur[v] = len(vr) / vr.get_avg_fps()
    for q in Q:
        if abs(dur[q['video_rel']] - float(q['realtime'])) > 1.0: bad.append(('realtime', q['id'], round(dur[q['video_rel']], 2), q['realtime']))
print('mismatches', len(bad)); [print(' ', b) for b in bad[:30]]
sys.exit(1 if bad else 0)
