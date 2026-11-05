import json, pandas as pd
from huggingface_hub import hf_hub_download
p = hf_hub_download('lmms-lab/LVBench', 'data/train-00000-of-00001.parquet', repo_type='dataset', local_dir='data/lvbench_meta')
df = pd.read_parquet(p); dur = json.load(open('data/lvb76_durations.json'))
def ts(s):
    q = [int(x) for x in s.strip().split(':')]; return q[0]*3600+q[1]*60+q[2] if len(q) == 3 else q[0]*60+q[1]
n = 0
with open('data/lvb_mcq76.jsonl', 'w') as f:
    for _, r in df[df.key.isin(dur)].iterrows():
        try: a, b = [ts(x) for x in r.time_reference.split('-')]
        except Exception: continue
        if b < a: continue
        f.write(json.dumps(dict(uid=str(r.uid), video=r.key, question=r.question, answer=r.answer, a=a, b=b, duration=dur[r.key], qtype=list(r.question_type), vtype=r.type)) + '\n'); n += 1
print('wrote', n)

