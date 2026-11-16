"""ovo-133 question counts after each filter, ActivityNet / YouCook2 training split, old (686 videos encoded in ovo-111) vs new (1,384 encoded in ovo-133)."""
import json, os, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QT = json.load(open(f'{B}/data/vmt/qa_time.json')); QF = json.load(open(f'{B}/data/vmt/qa_final.json')); SPL = json.load(open(f'{B}/data/vmt/split.json'))
SEL = {x['stem'] for x in json.load(open(f'{B}/results/r133/data/sel133.json'))}
stem = lambda x: os.path.basename(x['video'])[:-4]
grp = lambda s: 'new' if s in SEL else ('old' if os.path.exists(f'{B}/results/r111/tiles/{s}.npz') else 'none')
C = collections.defaultdict(collections.Counter)
for x in QT:
    if x['source'] == 'Panda-70M': continue
    C[x['source']]['1 题干里恰有一个时间段、选项无时间、非时间定位/间隔题（全部题型）'] += 1
    if x['fmt'] == 'mc': C[x['source']]['2 其中选择题'] += 1
for x in QF:
    if x['source'] == 'Panda-70M': continue
    C[x['source']]['3 视频已下载、证据在视频结束前（选择题）'] += 1
    if x['split'] == 'train':
        C[x['source']]['4 其中训练划分'] += 1; C[x['source']][f"5 训练划分·{'原有已编码视频' if grp(x['stem']) == 'old' else ('本次新编码视频' if grp(x['stem']) == 'new' else '未编码')}"] += 1
OLD = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); NEW = json.load(open(f'{B}/results/r133/data/streams_train133.json'))
QI = {x['id']: x for x in QF}
for nm, S in (('原有', OLD), ('本次新', NEW)):
    ask = collections.Counter(); kept = {}
    for s in S:
        for pc in s['pieces']:
            for x in [q for q in QF if False]: pass
        for q in s['qs']:
            if q['fmt'] == 'mc': kept[q['id']] = 1
    for i in kept: C[QI[i]['source']][f'6 {nm}流·过歧义过滤后（去重）'] += 1
    asked = set()
    for s in S:
        for pc in s['pieces']: asked.add(pc['stem'])
    for x in QF:
        if x['split'] == 'train' and x['stem'] in asked and x['source'] != 'Panda-70M' and ((nm == '原有') == (grp(x['stem']) == 'old')): C[x['source']][f'5b {nm}流里出现过的视频上的选择题'] += 1
keys = sorted({k for c in C.values() for k in c})
print('| 步骤 | ActivityNet | YouCook2 | 合计 |'); print('|---|---|---|---|')
for k in keys: print(f"| {k[2:] if k[1] == ' ' else k[3:]} | {C['ActivityNet'][k]:,} | {C['YouCook2'][k]:,} | {C['ActivityNet'][k] + C['YouCook2'][k]:,} |")

