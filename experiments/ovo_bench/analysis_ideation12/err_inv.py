
import json, glob, os, collections
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
def load(pattern, cond=None, reading=None, M=None, score=None):
    D={}
    for f in [f for f in glob.glob(E+'/'+pattern, recursive=True) if os.path.isfile(f)]:
        for line in open(f, errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q'): continue
            if cond and x.get('cond')!=cond: continue
            if reading and x.get('reading')!=reading: continue
            if M and x.get('M')!=M: continue
            if score and x.get('score_kind')!=score: continue
            if 'correct' not in x: continue
            D[x['id']]=x
    return D
S={}
S['A_abl']=load('ovo_bench/results/lvb_abl/**/*.jsonl','store','main',8192,'use')
S['A_r22']=load('ovo_bench/results/r22/lvb_p*.jsonl','store','main',8192,'use')
S['A_s18']=load('ovo_bench/results/lvb_s18/**/*.jsonl','store','main',8192,'use')
S['rand']=load('ovo_bench/results/lvb_abl/**/*.jsonl','random','main',8192,'use')
S['full_a']=load('ovo_bench/results/lvb_main/**/*.jsonl','full','main')
S['full_b']=load('ovo_bench/results/lvb_topup/**/*.jsonl','full','main')
S['win_a']=load('ovo_bench/results/lvb_main/**/*.jsonl','window','main')
S['win_b']=load('ovo_bench/results/lvb16k/**/*.jsonl','window','main')
S['A16']=load('ovo_bench/results/lvb16k/**/*.jsonl','store','main',16384,'use')
S['boost']=load('ovo_bench/results/lvb_sem/**/*.jsonl','store','boost_oracle')
for k,v in S.items():
    if v: print(k, len(v), round(100*sum(x['correct'] for x in v.values())/len(v),1))
full={**S['full_a'],**S['full_b']}; print('full union', len(full), round(100*sum(x['correct'] for x in full.values())/len(full),1))
P=E+'/memory_splice/results/lvb_evonly'
print(os.listdir(P)[:20] if os.path.isdir(P) else 'no evonly dir')
fs=[f for f in glob.glob(P+'/**/*.jsonl',recursive=True) if os.path.isfile(f)]
if fs:
    print(open(fs[0]).readline()[:900])
    cn=collections.Counter()
    for f in fs:
        for line in open(f):
            try: x=json.loads(line)
            except: continue
            cn[str(x.get('cond') or x.get('reading') or x.get('mode') or x.get('arm'))]+=1
    print(cn)

