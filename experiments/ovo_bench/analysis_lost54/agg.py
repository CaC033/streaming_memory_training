
import json,re,collections
inv=json.load(open('inventory.json'))
A=collections.OrderedDict()
for k,n,nu,acc in inv:
    p=k.split('|'); p[1]=re.sub(r'_(t|p)\d+$','',p[1])
    kk='|'.join(p)
    a=A.setdefault(kk,[0,0.0]); a[0]+=n; a[1]+=acc*n
for kk,(n,s) in A.items():
    d=kk.split('|')
    if d[0] in ('lvb_sem','lvb_unfreeze','r47','r49','t48','lvb_abl','r50','r51','lvb_kvcodec','lvb_ins','lvb_ins14','lvb_kf','lvb_kf15','lvb_kf4','r46','r25','r26','r28','lvb_notes','lvb_capsel','lvb_cap8sel') and (d[3] in ('main','sdpa_ref','a','frozen','boost_oracle','boost_rand3','store') or 'main' in d[3] or 'frozen' in d[3] or d[0] in('lvb_unfreeze','r49','r47','t48')):
        print(kk,n,round(s/n,4),sep='\t')

