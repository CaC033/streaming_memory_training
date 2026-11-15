
import csv, numpy as np, collections
C=list(csv.DictReader(open('rescore_conditions.csv'))); P=list(csv.DictReader(open('rescore_pairs.csv')))
V=[r for r in C if r['right_4order_avg']!='']
print('conditions with 4 orders:',len(V))
for k in ('right_raw_o0','right_m1_lovo_posmean','right_m2_lovo_gtbalanced'):
    e=np.array([int(r[k])-int(r['right_4order_avg']) for r in V]); print(k,'mean err %.1f  mean abs err %.1f  max abs %d'%(e.mean(),abs(e).mean(),abs(e).max()))
print('per-question agreement with avg: m1 %.3f raw %.3f'%(np.mean([int(r['n_same_m1_vs_avg'])/int(r['n']) for r in V]),np.mean([int(r['n_same_raw_vs_avg'])/int(r['n']) for r in V])))
# split by kind: detail store present (r123) vs segment-only
for pref in ('r123/lvb','r117','r118','r119','r120','r121','r122'):
    S=[r for r in V if r['set'].startswith(pref)]
    if not S: continue
    for k in ('right_raw_o0','right_m1_lovo_posmean','right_m2_lovo_gtbalanced'):
        e=np.array([int(r[k])-int(r['right_4order_avg']) for r in S]); print(' ',pref,len(S),k[6:12],'mean err %.1f mae %.1f'%(e.mean(),abs(e).mean()),end=' |')
    print()
print('--- r123 conditions')
for r in C:
    if r['set'] in('r123/lvb',): print(r['condition'],r['right_raw_o0'],r['right_m1_lovo_posmean'],r['right_m2_lovo_gtbalanced'],r['right_4order_avg'],r['n_same_m1_vs_avg'],r['n_same_raw_vs_avg'])
VP=[r for r in P if r['avg_diff']!='']
print('pairs with avg:',len(VP))
for m in ('raw','m1','m2'):
    e=np.array([int(r[m+'_diff'])-int(r['avg_diff']) for r in VP]); print(m,'pair diff err: mean %.1f mae %.1f max %d ; sign agreement (|avg|>=5): %.2f'%(e.mean(),abs(e).mean(),abs(e).max(), np.mean([np.sign(int(r[m+'_diff']))==np.sign(int(r['avg_diff'])) for r in VP if abs(int(r['avg_diff']))>=5])))
print('--- r123 pairs')
for r in P:
    if r['set']=='r123/lvb': print(r['a'],'-',r['b'],'| raw',r['raw_diff'],[r['raw_lo'],r['raw_hi']],'| m1',r['m1_diff'],[r['m1_lo'],r['m1_hi']],'| m2',r['m2_diff'],[r['m2_lo'],r['m2_hi']],'| avg',r['avg_diff'],[r['avg_lo'],r['avg_hi']])
B=list(csv.DictReader(open('rescore_position_bias.csv')))
print('--- position bias (mean centred score A..D | predicted letters | gt letters)')
for r in B:
    if (r['set'],r['condition']) in [('r123/lvb','r0'),('r123/lvb','W2:own'),('r123/lvb','masked_none'),('r116/lvb','carved_none'),('r100/s1lvb','b1'),('r100/s1lvb','full'),('r100/s1lvb','perhead'),('r100/s1lvb','qonly'),('r107/lvb','own'),('r107/lvb','carved_none'),('r104/lvb_warm','own'),('r71/v','C0'),('r71/v','S1'),('r79/v','B2048'),('r70/v','B1'),('r70/v','S1'),('r118/eval/L_final_lvb.jsonl','own'),('r118/eval/L_final_lvb.jsonl','none'),('r102/s1lvb','b1'),('r102/s1lvb','full')]:
        print(r['set'],r['condition'],'|',r['mean_centred_score_A'],r['B'],r['C'],r['D'],'| pred',r['pred_A'],r['pred_B'],r['pred_C'],r['pred_D'],'| gt',r['gt_A'],r['gt_B'],r['gt_C'],r['gt_D'])

