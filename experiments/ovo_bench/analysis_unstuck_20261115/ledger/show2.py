
import csv
C=list(csv.DictReader(open('rescore_conditions.csv'))); P=list(csv.DictReader(open('rescore_pairs.csv')))
def f(r,m):
    if r[m+'_diff']=='': return '-'
    return '%+.0f[%+.0f,%+.0f]'%(float(r[m+'_diff']),float(r[m+'_lo']),float(r[m+'_hi']))
def cond(s,names=None):
    return '; '.join('%s %s/%s/%s/%s'%(r['condition'],r['right_raw_o0'],r['right_m1_lovo_posmean'],r['right_single_order_mean4'] or '-',r['right_4order_avg'] or '-') for r in C if r['set']==s and (names is None or r['condition'] in names))
def pairs(s,sel):
    for r in P:
        if r['set']==s and (r['a'],r['b']) in sel: print('     %s - %s | raw %s | m1 %s | s4 %s | ens4 %s'%(r['a'],r['b'],f(r,'raw'),f(r,'m1'),f(r,'s4'),f(r,'avg')))
print('cond: raw/m1/s4mean/ens4')
for s,names,sel in [
 ('r86/v',None,[('c1','c0'),('c4','c0'),('c5','c0')]),
 ('r88/v',['base','A','B','F'],[('A','base'),('B','base'),('F','base')]),
 ('r89/v',['base','1024_all','1024_none','1024_other'],[('1024_all','base'),('1024_all','1024_none'),('1024_all','1024_other')]),
 ('r90/lvb_m8/v',None,[('own','none'),('other','none'),('own','other'),('untrained','none')]),
 ('r91/lvb/v',None,[('A_side_trained_own','A_none'),('A_side_trained_own','A_side_trained_other'),('A_side_untrained_own','A_side_untrained_other')]),
 ('r93/v',['none','r1','r5'],[('r1','none'),('r5','none')]),
 ('r97/lvb',['qonly','kvonly_new_own','kvonly_new_oth','kvonly_old_own','refeed_old_own'],[('kvonly_new_own','qonly'),('kvonly_new_own','kvonly_new_oth'),('kvonly_new_own','kvonly_old_own')]),
 ('r98/v',['none','N_all','NX_all','O_all','mask_L2_N','mask_L3_N','mask_L4_N','mask_qonly_streampos'],[('N_all','none'),('N_all','NX_all')]),
 ('r99/lvb314',['none','N_all','NX_all','O_all'],[('N_all','none'),('N_all','NX_all')]),
 ('r85/lvb/v',['C0','qonly','distill_ev','distill_ctrl','distill_evonly','distill_oth','distill_own2'],[('distill_ev','C0'),('distill_ev','distill_ctrl'),('distill_evonly','qonly'),('distill_own2','distill_oth')]),
 ('r113/lvb',['carved_none','own','other','mean','own_or','other_or','masked_none','masked_evown','masked_evoth','c3own_0.005','c3oth_0.005'],[('own','carved_none'),('own','other'),('own_or','carved_none'),('own_or','other_or'),('masked_evown','masked_evoth'),('masked_evown','masked_none'),('c3own_0.005','c3oth_0.005'),('c3own_0.005','carved_none')]),
 ('r117/P1_lvb_part0.jsonl',None,[('P1:own','none'),('P1:own','P1:other')]),
 ('r118/eval/step0_lvb.jsonl',None,[('own','none'),('own','other')]),
 ('r118/eval/L_final_lvb.jsonl',None,[('own','none'),('own','other'),('other','none')]),
 ('r118/eval/L_final_rep_lvb.jsonl',None,[('own','none'),('own','other')]),
 ('r118/eval/PL_final_lvb.jsonl',None,[('own','none'),('own','other')]),
 ('r122/eval/L_25_lvb.jsonl',None,[('own','other')]),('r122/eval/L_50_lvb.jsonl',None,[('own','other')]),('r122/eval/L_100_lvb.jsonl',None,[('own','other'),('own','none')]),
 ('r122/eval/PC_25_lvb.jsonl',None,[('own','other')]),('r122/eval/PC_100_lvb.jsonl',None,[('own','other')]),
 ('r119/eval/N0_lvb.jsonl',['none','own','other','swap','ev'],[('own','none'),('own','other'),('own','swap'),('ev','none')]),
 ('r119/eval/G_lvb.jsonl',['none','own','other','swap','ev'],[('own','none'),('own','other'),('own','swap'),('ev','none')]),
 ('r120/eval/W60_lvb.jsonl',None,[]),
 ('r121/eval/Dft_lvb_part*.jsonl',None,[('own','none'),('own','other'),('a','none')]),
]:
    print('##',s); print('   ',cond(s,names)); pairs(s,sel)

