
import json,gzip
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
Q={}
for line in open(OB+'data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[str(d['id'])]={k:d.get(k) for k in ('ev_a','ev_b','duration','video_rel','task','realtime','gt','question')}
json.dump(Q,gzip.open(OB+'analysis_chk54/Q.json.gz','wt'))

