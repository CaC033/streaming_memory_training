
import csv
P=list(csv.DictReader(open('rescore_pairs.csv'))); C=list(csv.DictReader(open('rescore_conditions.csv')))
def f(r,m): return '-' if r[m+'_diff']=='' else '%+.0f[%+.0f,%+.0f]'%(float(r[m+'_diff']),float(r[m+'_lo']),float(r[m+'_hi']))
for s,sel in [('r84/v',None),('r96/v',[('L1_own','L1_oth'),('L2_own','L2_oth'),('L2b_own','L2b_oth'),('L3_own','L3_oth'),('L4_own','L4_oth'),('L1_own','qonly_streampos'),('L2_own','qonly_streampos')]),('r95/v',[('T_all_b2','TX_all_b2'),('UX_all_b0','T_all_b0')]),('r90/lvb_m1/v',None),('r102/s1lvb',[('full','b1')])]:
    print('##',s,'; '.join('%s %s/%s'%(r['condition'],r['right_raw_o0'],r['right_m1_lovo_posmean']) for r in C if r['set']==s)[:700])
    for r in P:
        if r['set']==s and (sel is None or (r['a'],r['b']) in sel): print('    %s - %s | raw %s | m1 %s'%(r['a'],r['b'],f(r,'raw'),f(r,'m1')))
# how many 2B in-system own-other pairs have CI excluding 0 under each scoring
import collections
k=collections.Counter()
for r in P:
    if r['model']=='2B' and r['set'].split('/')[0] in('r104','r106','r107','r111','r113','r116','r123') and 'own' in r['a'] and ('other' in r['b'] or 'oth' in r['b']):
        for m in ('raw','m1','avg','s4'):
            if r[m+'_diff']=='' : continue
            k[m,'n']+=1
            if float(r[m+'_lo'])>0: k[m,'pos']+=1
            if float(r[m+'_hi'])<0: k[m,'neg']+=1
print(dict(k))

