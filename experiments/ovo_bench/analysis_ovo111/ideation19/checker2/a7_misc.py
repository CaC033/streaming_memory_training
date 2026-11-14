
import pickle, numpy as np
from transformers import AutoTokenizer
OD='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2'
F=pickle.load(open(OD+'/feat.pkl','rb')); V=F['val']; L=F['lvb']
tok=AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
for cond in ('own_2048','other_2048','mean_2048','zero_2048'):
    ln=[];dl=[]
    for q,d in V.items():
        if len(d['options'])!=4: continue
        n=np.array([len(tok(' '+o,add_special_tokens=False)['input_ids']) for o in d['options']],float); x=np.array(d['lg'][cond])-np.array(d['lg']['none_2048'])
        ln.append(n-n.mean()); dl.append(x-x.mean())
    ln=np.concatenate(ln); dl=np.concatenate(dl)
    print(f'VAL {cond}-none: slope per option token {np.dot(ln,dl)/np.dot(ln,ln):+.3f} logit, corr {np.corrcoef(ln,dl)[0,1]:+.3f}, sd of centred delta {dl.std():.3f}')
for nm,src,ko,kx in (('VAL',V,'cos_own_ev','cos_oth_ev'),('LVB',L,'cos_own30','cos_oth_ev')):
    a=[];b=[]
    for q,d in src.items():
        if len(d['options'])!=4: continue
        x=np.array(d[ko]); y=np.array(d[kx]); a.append(x-x.mean()); b.append(y-y.mean())
    a=np.concatenate(a); b=np.concatenate(b); print(f'{nm}: within-question corr of option similarity, own-video evidence vs other-video same slot: {np.corrcoef(a,b)[0,1]:+.3f}')

