
import csv, numpy as np
P=[r for r in csv.DictReader(open('rescore_pairs.csv')) if r['s4_diff']!='']
for m in ('raw','m1','avg','s4','m1s4'):
    hw=[(float(r[m+'_hi'])-float(r[m+'_lo']))/2 for r in P]; print(m,'n',len(hw),'median half-width %.1f'%np.median(hw))
P2=[r for r in P if r['set'].startswith('r123')]
for m in ('raw','avg','s4'):
    hw=[(float(r[m+'_hi'])-float(r[m+'_lo']))/2 for r in P2 if 'masked' not in r['a']]; print('r123 full-system pairs',m,len(hw),'%.1f'%np.median(hw))
C=[r for r in csv.DictReader(open('rescore_conditions.csv')) if r['right_4order_avg']!='']
import collections
g=[int(r['right_4order_avg'])-float(r['right_single_order_mean4']) for r in C]
print('sum-scoring minus single-order mean over %d conditions: median %+.1f, min %+.1f, max %+.1f'%(len(g),np.median(g),min(g),max(g)))
sd=[np.std([int(x) for x in r['right_each_order_o0_o3'].split('/')],ddof=1) for r in C]
print('SD of right count across the 4 single orders: median %.1f, 90th pct %.1f, max %.1f'%(np.median(sd),np.percentile(sd,90),max(sd)))
for r in C:
    if (r['set'],r['condition']) in [('r123/lvb','r0'),('r123/lvb_b','r0'),('r123/lvb','W1:own'),('r123/lvb','W2:own'),('r123/lvb_b','g0.2:W1:own'),('r123/lvb','masked_none'),('r118/eval/L_final_lvb.jsonl','own'),('r118/eval/L_final_lvb.jsonl','other'),('r118/eval/L_final_lvb.jsonl','none')]:
        print(r['set'],r['condition'],'orig',r['right_raw_o0'],'each',r['right_each_order_o0_o3'],'mean4',r['right_single_order_mean4'],'sum',r['right_4order_avg'],'m1',r['right_m1_lovo_posmean'],'m1 each',r['right_m1_each_order'],'m1 mean4',r['right_m1_single_order_mean4'])

