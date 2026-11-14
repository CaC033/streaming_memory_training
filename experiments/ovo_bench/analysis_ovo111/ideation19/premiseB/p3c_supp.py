
import json, re, random
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
tok=lambda s: re.findall(r"[a-z0-9']+", s.lower()); first=lambda o:(tok(o) or [''])[0]
PAIRS=[]
for f in ('data/vmt/streams_train_askall.json','data/vmt/streams_train_extra.json'):
    L_=json.load(open(f'{B}/{f}')); by={s['target']:s for s in L_}; seen=set()
    for s in L_:
        if s['target'] in seen: continue
        p_=by[s['partner']]; seen|={s['target'],p_['target']}; PAIRS.append((s,p_))
ORDER=list(range(len(PAIRS))); random.Random(111).shuffle(ORDER)
# question-evaluations (a question is asked in every stream it appears in)
ev_all=[q['id'] for s,p in PAIRS for st in (s,p) for q in st['qs'] if q['fmt']=='mc']
ev150=[q['id'] for k in ORDER[:150] for st in PAIRS[k] for q in st['qs'] if q['fmt']=='mc']
print('- 训练流里的题次（同一题在多条流里各算一次）：全部', len(ev_all), '；前 150 对', len(ev150))
for nm,ids in (('训练流题次',ev_all),('前150对题次',ev150),('训练流去重',sorted(set(ev_all)))):
    X=[QF[i] for i in ids]; yn=[x for x in X if {first(o) for o in x['options']}<={'yes','no'} and len({first(o) for o in x['options']})==2]
    print(f"- {nm}：每个选项以 Yes/No 开头 {len(yn)}，答 No {sum(first(x['options'][x['gt']])=='no' for x in yn)}；正确=最长（含并列）{sum(len(x['options'][x['gt']])==max(map(len,x['options'])) for x in X)/len(X):.3f}")

