
import json,glob,os,gzip,collections
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/"
LVT={'entity recognition','event understanding','key information retrieval','reasoning','summarization','temporal grounding'}
SPEC=[]  # (label, dir-glob, reading-or-None, extra filter)
def A(lab,g,rd,**f): SPEC.append((lab,g,rd,f))
A('o03','lvb_main/store_use_b0_M8192_p*.jsonl','main'); A('o03T','lvb_topup/store_use_b0_M8192_*.jsonl','main')
for rd in ['other_store','no_store','state_reset']:
    A('o03_'+rd,'lvb_main/store_use_b0_M8192_p*.jsonl',rd); A('o03T_'+rd,'lvb_topup/store_use_b0_M8192_*.jsonl',rd)
A('full','lvb_main/full_use_b0_M8192_p*.jsonl','main'); A('fullT','lvb_topup/full_use_b0_M8192_*.jsonl','main')
for pre,lab in [('window_use_b0_M8192','window'),('random_use_b0_M8192','random_keep'),('store_drift_b4_M8192','drift4'),('deltas_use_b4_M8192','deltas8')]:
    A(lab,'lvb_main/%s_p*.jsonl'%pre,'main'); A(lab+'T','lvb_topup/%s_*.jsonl'%pre,'main')
A('nogroup','lvb_abl/store_use_nogroup_M8192_p*.jsonl','main',nogroup='1')
A('redraw','lvb_abl/random_redraw_M8192_p*.jsonl','main',redraw='1')
A('k16','lvb16k/store_use_b0_M16384_p*.jsonl','main'); A('deltas16','lvb16k/deltas_use_b4_M16384_p*.jsonl','main')
for rd in ['main','sdpa_ref','boost_oracle','boost_rand3','logcount']:
    A('o04_'+rd,'lvb_sem/sem_store_use_M8192_p*.jsonl',rd); A('o04T_'+rd,'lvb_sem/sem_store_use_M8192_t*.jsonl',rd)
for rd in ['frozen','decay','age']: A('o06_'+rd,'lvb_unfreeze/p*.jsonl',rd)
A('o12','lvb_rec12/rec_store_use_M8192_p*.jsonl','main'); A('o12T','lvb_rec12/rec_store_use_M8192_t*.jsonl','main')
A('o13','lvb_rec13/rec_store_use_M8192_p*.jsonl','main'); A('o13T','lvb_rec13/rec_store_use_M8192_t*.jsonl','main')
A('o17','lvb_s17/kf4_p*.jsonl','main')
for rd in ['main','rec','rec_m','other','other_m']: A('o18_'+rd,'lvb_s18/kf_p*.jsonl',rd)
for rd in ['main','rec_m','other_m']: A('o20_'+rd,'r20/lvb_p*.jsonl',rd)
for rd in ['main','rec','rec_m','rec_rs','rec_so','other','other_m','other_rs','other_so']: A('o21_'+rd,'r21/lvb_p*.jsonl',rd)
for rd in ['main','rec_m','other_m']: A('o22_'+rd,'r22/lvb_p*.jsonl',rd)
for rd in ['a','a_stream','a_rec']: A('o49_'+rd,'r49/p*.jsonl',rd)
for rd in ['main','sdpa_ref','boost_oracle','boost_rand3']: A('r54_'+rd,'r54/*.jsonl',rd)
OUT={}; FILES={}
for lab,g,rd,flt in SPEC:
    fs=sorted(f for f in glob.glob(OB+g) if 'smoke' not in f); FILES[lab]=[os.path.basename(f) for f in fs]
    D=collections.defaultdict(list)
    for f in fs:
        tag=os.path.basename(f)
        for line in open(f,errors='ignore'):
            if '"logits"' not in line: continue
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'correct' not in x: continue
            if x.get('track') not in (None,'lvbench') or x.get('task') not in LVT: continue
            if x.get('reading')!=rd: continue
            if any(str(x.get(k))!=v for k,v in flt.items()): continue
            lg=x['logits']; lg=json.loads(lg) if isinstance(lg,str) else lg
            gt=int(x['gt']); mg=lg[gt]-max(v for j,v in enumerate(lg) if j!=gt)
            D[str(x['id'])].append([int(x['correct']),int(x['pred']),round(mg,4),x.get('n_boost'),x.get('mass_ref'),tag,x.get('seed'),x.get('video'),str(x.get('nogroup')),x.get('M')])
    OUT[lab]=D
    print(lab,len(fs),len(D),sum(len(v)>1 for v in D.values()),flush=True)
T={}
for f in sorted(glob.glob(OB+'t48/p*.jsonl')):
    for line in open(f):
        x=json.loads(line); T[str(x['id'])]=dict(gt=x['gt'],res=x['res'])
json.dump(dict(R=OUT,T=T,F=FILES),gzip.open('/tmp/mychk54.json.gz','wt'))

