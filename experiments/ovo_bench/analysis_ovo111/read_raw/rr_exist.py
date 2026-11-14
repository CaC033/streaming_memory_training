
import json, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
qid={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
for fn in ('streams_train_askall.json','streams_train_extra.json'):
    S=json.load(open(f'{B}/data/vmt/{fn}')); n=0; no=0; hasno=0
    for s in S:
        for q in s['qs']:
            x=qid[q['id']]
            if q['fmt']=='mc' and 'object-existence' in x['type']:
                n+=1; hasno+=any(o.strip().lower().startswith('no') for o in x['options']); no+=x['options'][x['gt']].strip().lower().startswith('no')
    print(fn,'existence mc',n,'有No选项',hasno,'正确为No',no)

