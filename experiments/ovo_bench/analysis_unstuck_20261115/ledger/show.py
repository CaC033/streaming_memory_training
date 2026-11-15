
import csv, sys
C=list(csv.DictReader(open('rescore_conditions.csv'))); P=list(csv.DictReader(open('rescore_pairs.csv')))
def f(r,m):
    if r[m+'_diff']=='': return '-'
    return '%+.0f [%+.0f,%+.0f]'%(float(r[m+'_diff']),float(r[m+'_lo']),float(r[m+'_hi']))
sets=sys.argv[1:]
for s in sets:
    print('##',s)
    print('  cond: raw/m1/m2/ens4/s4mean :', '; '.join('%s %s/%s/%s/%s/%s'%(r['condition'],r['right_raw_o0'],r['right_m1_lovo_posmean'],r['right_m2_lovo_gtbalanced'],r['right_4order_avg'] or '-',r['right_single_order_mean4'] or '-') for r in C if r['set']==s))
    for r in P:
        if r['set']==s: print('   %s - %s | raw %s | m1 %s | m2 %s | ens4 %s | s4 %s | m1s4 %s'%(r['a'],r['b'],f(r,'raw'),f(r,'m1'),f(r,'m2'),f(r,'avg'),f(r,'s4'),f(r,'m1s4')))

