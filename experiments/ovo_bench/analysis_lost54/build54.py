
import json,glob,os,gzip,collections
OB="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
# label: (glob list, filter dict)  filter keys compared with str(x.get(k))
S=[]
def add(lab, pats, **flt): S.append((lab,pats,flt))
st='store'
add('o03_main_p',['results/lvb_main/store_use_b0_M8192_p*.jsonl'],cond=st,reading='main')
add('o03_main_t',['results/lvb_topup/store_use_b0_M8192_p*.jsonl','results/lvb_topup/store_use_b0_M8192_qwx.jsonl'],cond=st,reading='main')
for r in ['other_store','no_store','state_reset','store_count']:
    add('o03_'+r,['results/lvb_main/store_use_b0_M8192_p*.jsonl','results/lvb_topup/store_use_b0_M8192_p*.jsonl','results/lvb_topup/store_use_b0_M8192_qwx.jsonl'],cond=st,reading=r)
add('full',['results/lvb_main/full_use_b0_M8192_p*.jsonl','results/lvb_topup/full_use_b0_M8192_p*.jsonl','results/lvb_topup/full_use_b0_M8192_qwx.jsonl'],cond='full',reading='main')
for pre,lab in [('window_use_b0_M8192','window'),('random_use_b0_M8192','random_keep'),('store_drift_b4_M8192','drift4'),('deltas_use_b4_M8192','deltas8')]:
    add(lab,['results/lvb_main/%s_p*.jsonl'%pre,'results/lvb_topup/%s_p*.jsonl'%pre,'results/lvb_topup/%s_qwx.jsonl'%pre],reading='main')
add('nogroup',['results/lvb_abl/store_use_nogroup_M8192_p*.jsonl'],reading='main')
add('redraw',['results/lvb_abl/random_redraw_M8192_p*.jsonl'],reading='main')
add('k16',['results/lvb16k/store_use_b0_M16384_p*.jsonl'],reading='main')
add('deltas16',['results/lvb16k/deltas_use_b4_M16384_p*.jsonl'],reading='main')
add('drift16',['results/lvb16k/store_drift_b4_M16384_p*.jsonl'],reading='main')
for r in ['main','sdpa_ref','boost_oracle','boost_rand3','boost_tfidf3','logcount']:
    add('o04_'+r+'_p',['results/lvb_sem/sem_store_use_M8192_p*.jsonl'],reading=r)
    add('o04_'+r+'_t',['results/lvb_sem/sem_store_use_M8192_t*.jsonl'],reading=r)
for r in ['frozen','decay','age']: add('o06_'+r,['results/lvb_unfreeze/p*.jsonl'],reading=r)
add('o08_main',['results/lvb_stateswap/stateswap_store_use_M8192_p*.jsonl'],reading='main')
add('o12_main',['results/lvb_rec12/rec_store_use_M8192_p*.jsonl'],reading='main')
add('o12_main_t',['results/lvb_rec12/rec_store_use_M8192_t*.jsonl'],reading='main')
add('o13_main',['results/lvb_rec13/rec_store_use_M8192_p*.jsonl'],reading='main')
add('o13_main_t',['results/lvb_rec13/rec_store_use_M8192_t*.jsonl'],reading='main')
add('o14_main',['results/lvb_ins14/**/*.jsonl'],reading='main')
add('o15_main',['results/lvb_kf15/**/*.jsonl'],reading='main')
add('o17_main',['results/lvb_s17/kf4_p*.jsonl'],reading='main')
for r in ['main','rec','rec_m','hr_m','other','other_m','sem','sem_m','other_sem_m']: add('o18_'+r,['results/lvb_s18/kf_p*.jsonl'],reading=r)
for r in ['main','rec','rec_m','other_m']: add('o20_'+r,['results/r20/lvb_p*.jsonl'],reading=r)
for r in ['main','rec','rec_m','rec_rs','rec_so','other','other_m','other_rs','other_so','notime','shuf','tidx']: add('o21_'+r,['results/r21/lvb_p*.jsonl'],reading=r)
for r in ['main','rec_m','other_m','n8_m','o8_m','s8_m']: add('o22_'+r,['results/r22/lvb_p*.jsonl'],reading=r)
for r in ['a','b','a_rec','b_rec','a_stream']: add('o47_'+r,['results/r47/p*.jsonl'],reading=r)
for r in ['a','a_stream','a_rec','a_rec_nh','a_rec_nt','a_rec_tc']: add('o49_'+r,['results/r49/p*.jsonl'],reading=r)
LVT={'entity recognition','event understanding','key information retrieval','reasoning','summarization','temporal grounding'}
OUT={}; SRC={}
for lab,pats,flt in S:
    D={}; nf=0
    fl=[]
    for p in pats: fl+=[f for f in glob.glob(OB+p,recursive=True) if os.path.isfile(f) and 'smoke' not in f]
    for f in sorted(set(fl)):
        nf+=1
        for line in open(f,errors='ignore'):
            if '"logits"' not in line: continue
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'correct' not in x: continue
            if x.get('track') not in (None,'lvbench'): continue
            if x.get('task') not in LVT: continue
            if any(str(x.get(k))!=v for k,v in flt.items()): continue
            if lab in('nogroup',) and str(x.get('nogroup'))!='1': continue
            if lab=='redraw' and str(x.get('redraw'))!='1': continue
            lg=x['logits']; lg=json.loads(lg) if isinstance(lg,str) else lg
            gt=int(x['gt']); mg=lg[gt]-max(v for j,v in enumerate(lg) if j!=gt)
            rec=[int(x['correct']),int(x['pred']),round(mg,4)]
            if 'boost' in lab: rec+=[x.get('n_boost'),x.get('mass_ref')]
            D[str(x['id'])]=rec
    OUT[lab]=D; SRC[lab]=nf
    print(lab,nf,len(D),round(sum(v[0] for v in D.values())/max(1,len(D)),4),flush=True)
Q={}
for line in open(OB+'data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[str(d['id'])]={k:d.get(k) for k in ('ev_a','ev_b','duration','video_rel','task','realtime','gt','in76')}
json.dump(dict(R=OUT,Q=Q,src=SRC),gzip.open(OB+'analysis_lost54/runs54.json.gz','wt'))
print('size',os.path.getsize(OB+'analysis_lost54/runs54.json.gz'))

