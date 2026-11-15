
import csv, numpy as np
B=list(csv.DictReader(open('rescore_position_bias.csv')))
for m in ('9B','9B full LVBench','2B','0.8B'):
    v=[max(abs(float(r[k])) for k in ('mean_centred_score_A','B','C','D')) for r in B if r['model']==m]
    print(m,len(v),'max |position mean| per condition: median %.2f, 90th pct %.2f, max %.2f'%(np.median(v),np.percentile(v,90),max(v)))
v=[(max(abs(float(r[k])) for k in ('mean_centred_score_A','B','C','D')),r['set'],r['condition']) for r in B if r['model']=='9B']
print(sorted(v)[-4:])
d=[max(abs(float(r[k])) for k in ('mean_centred_score_A','B','C','D')) for r in B if r['model']=='9B' and r['condition'] in ('C0','c0','base','none','B8192','A_none','H8192')]
print('9B detail-store-only readings',len(d),'max %.2f'%max(d))

