"""analyze_r21.py (ovo-21): tables for state-restore and record-part readings. Usage: python3 analyze_r21.py [results/r21]"""
import json, glob, collections, math, random, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r21'
OUT = []
def P(*a): OUT.append(' '.join(str(x) for x in a))
def load(pat):
    R = collections.defaultdict(dict)
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            d = json.loads(l)
            if d.get('kind') == 'q': R[d['id']][d['reading']] = d
    return R
def sm(x):
    m = max(x); e = [math.exp(v - m) for v in x]; s = sum(e); return [v / s for v in e]
ZH = {'event understanding': '事件理解', 'temporal grounding': '时间定位', 'summarization': '总结', 'entity recognition': '实体识别',
      'key information retrieval': '关键信息', 'reasoning': '推理'}
AGG = {'event understanding', 'temporal grounding', 'summarization'}
NAME = {'main': '只读视觉（细节库 A）', 'rec': '+ 记录，多读 2K（一步）', 'rec_two': '+ 记录，多读 2K（两步，不还原）',
        'rec_rs': '+ 记录，多读 2K，读完还原循环状态', 'rec_so': '+ 记录只留它造成的状态（去掉记录 KV）',
        'rec_m': '+ 记录，同预算', 'rec_m_rs': '+ 记录，同预算，还原循环状态',
        'other': '+ 别的视频记录，多读 2K（一步）', 'other_two': '+ 别的视频记录，多读 2K（两步）', 'other_rs': '+ 别的视频记录，还原循环状态',
        'other_so': '+ 别的视频记录只留状态', 'other_m': '+ 别的视频记录，同预算', 'other_m_rs': '+ 别的视频记录，同预算，还原循环状态',
        'notime': '+ 记录去掉时间', 'tidx': '+ 只留时间 + 每条前 8 词', 'oldh': '+ 记录前半（按 token）', 'newh': '+ 记录后半（按 token）',
        'shuf': '+ 记录打乱顺序'}
ORDER = ['main', 'rec', 'rec_two', 'rec_rs', 'rec_so', 'rec_m', 'rec_m_rs', 'other', 'other_two', 'other_rs', 'other_so', 'other_m', 'other_m_rs',
         'notime', 'tidx', 'oldh', 'newh', 'shuf']
def boot(R, ids, a, b, B=2000):
    if not ids: return float('nan'), float('nan'), float('nan'), float('nan')
    dv = collections.defaultdict(list)
    for i in ids: dv[R[i]['main']['video']].append(R[i][a]['correct'] - R[i][b]['correct'])
    vids = list(dv); random.seed(0); out = []
    for _ in range(B):
        s = []
        for v in random.choices(vids, k=len(vids)): s += dv[v]
        if s: out.append(100 * sum(s) / len(s))
    out.sort(); B = len(out); d = 100 * sum(sum(v) for v in dv.values()) / len(ids)
    return d, out[int(.025 * B)], out[int(.975 * B)], sum(o > 0 for o in out) / B
def acc(R, ids, a): return 100 * sum(R[i][a]['correct'] for i in ids) / len(ids) if ids else float('nan')

def lvb(R, title):
    ids_all = [i for i in R if 'main' in R[i]]
    tasks = sorted({R[i]['main']['task'] for i in ids_all}, key=lambda t: (t not in AGG, t))
    tre = re.compile(r'\d{1,2}:\d{2}')
    Q = {}
    for l in open('data/lvb_full_stream.jsonl'):
        d = json.loads(l); Q[d['id']] = d
    for sub_name, ids in [('全部题', ids_all), ('内容对照子集（有别的视频记录）', [i for i in ids_all if 'other' in R[i]])]:
        cols = [('全部', ids), ('聚合类', [i for i in ids if R[i]['main']['task'] in AGG]), ('细节类', [i for i in ids if R[i]['main']['task'] not in AGG])]
        cols += [(ZH.get(t, t), [i for i in ids if R[i]['main']['task'] == t]) for t in tasks]
        cols += [('题干写明时间', [i for i in ids if tre.search(Q[i]['question'])])]
        P(f'\n## {title}：{sub_name}\n')
        P('| 读法 | ' + ' | '.join(f'{c} ({len(s)})' for c, s in cols) + ' | 改答案比例 | 平均最高概率 |')
        P('|' + '---|' * (len(cols) + 3))
        for a in ORDER:
            if not all(a in R[i] for i in ids): continue
            cells = []
            for c, s in cols:
                x = acc(R, s, a); y = acc(R, s, 'main')
                cells.append(f'{x:.1f}' if a == 'main' else f'{x:.1f} ({x - y:+.1f})')
            ch = sum(R[i][a]['pred'] != R[i]['main']['pred'] for i in ids) / len(ids)
            mp = sum(max(sm(R[i][a]['logits'])) for i in ids) / len(ids)
            P(f'| {NAME[a]} | ' + ' | '.join(cells) + f' | {100 * ch:.1f}% | {mp:.3f} |')
    ctl = [i for i in ids_all if 'other' in R[i]]
    CON = [('rec_rs', 'rec_two', ids_all), ('rec_rs', 'main', ids_all), ('rec_m_rs', 'main', ids_all), ('rec_m_rs', 'rec_m', ids_all),
           ('other_rs', 'other_two', ctl), ('other_rs', 'main', ctl), ('other_two', 'main', ctl), ('rec_rs', 'other_rs', ctl), ('rec_two', 'other_two', ctl),
           ('other_m_rs', 'other_m', ctl), ('rec_m_rs', 'other_m_rs', ctl),
           ('rec_so', 'main', ids_all), ('other_so', 'main', ctl), ('rec_so', 'other_so', ctl),
           ('oldh', 'newh', [i for i in ids_all if 'oldh' in R[i]]), ('notime', 'rec', ids_all), ('tidx', 'main', ids_all), ('rec', 'main', ids_all),
           ('shuf', 'rec', ids_all)]
    P(f'\n## {title}：主要对比（按视频重采样 95% CI；P>0 = 重采样中差值为正的比例）\n')
    P('| 对比 | 题数 | 全部 | 聚合类 | 细节类 | 题干写明时间 | P>0（全部） |')
    P('|---|---|---|---|---|---|---|')
    for a, b, ids in CON:
        ids = [i for i in ids if a in R[i] and b in R[i]]
        if not ids: continue
        row = []
        for s in [ids, [i for i in ids if R[i]['main']['task'] in AGG], [i for i in ids if R[i]['main']['task'] not in AGG],
                  [i for i in ids if tre.search(Q[i]['question'])]]:
            d, lo, hi, pp = boot(R, s, a, b); row.append(f'{d:+.1f} [{lo:+.1f}, {hi:+.1f}]')
        pp = boot(R, ids, a, b)[3]
        P(f'| {NAME[a]} − {NAME[b]} | {len(ids)} | ' + ' | '.join(row) + f' | {pp:.2f} |')
    s2 = [i for i in ids_all if 'oldh' in R[i]]
    P(f'\n记录各部分的平均文字 token：' + '，'.join(f'{a} {sum(R[i][a]["n_text"] for i in s2 if a in R[i]) / max(1, sum(a in R[i] for i in s2)):.0f}' for a in ['rec', 'notime', 'tidx', 'oldh', 'newh']))
    P(f'两步与一步预测一致：rec {sum(R[i]["rec"]["pred"] == R[i]["rec_two"]["pred"] for i in ids_all)}/{len(ids_all)}，'
      f'other {sum(R[i]["other"]["pred"] == R[i]["other_two"]["pred"] for i in ctl)}/{len(ctl)}')

BT = ['EPM', 'HLD', 'ASI']
def ovo(R, title):
    n0 = sum('main' in R[i] for i in R)
    ids_all = [i for i in R if 'main' in R[i] and 'rec_rs' in R[i]]   # questions whose record is non-empty at the question time
    P(f'\nOVO：{n0} 题中 {len(ids_all)} 题在提问时已有记录（其余记录为空，所有记录读法等于只读视觉），下表只用这些题。')
    tasks = sorted({R[i]['main']['task'] for i in ids_all}, key=lambda t: (t not in BT, t))
    def tot(ids, a):
        byt = collections.defaultdict(list)
        for i in ids: byt[R[i]['main']['task']].append(R[i][a]['correct'])
        bt = [100 * sum(v) / len(v) for t, v in byt.items() if t in BT]; rt = [100 * sum(v) / len(v) for t, v in byt.items() if t not in BT]
        return (sum(bt) / len(bt) + sum(rt) / len(rt)) / 2, sum(bt) / len(bt), sum(rt) / len(rt), {t: 100 * sum(v) / len(v) for t, v in byt.items()}
    for sub_name, ids in [('有记录的题', ids_all), ('内容对照子集', [i for i in ids_all if 'other' in R[i]])]:
        P(f'\n## {title}：{sub_name}（总分 = 回溯 3 类与实时 6 类各按题型平均后再平均）\n')
        P('| 读法 | 总分 | 回溯 | 实时 | ' + ' | '.join(tasks) + ' | 改答案比例 | 平均最高概率 |')
        P('|' + '---|' * (len(tasks) + 6))
        m0 = tot(ids, 'main')
        for a in ORDER:
            if not all(a in R[i] for i in ids): continue
            t_ = tot(ids, a)
            f = lambda x, y: f'{x:.1f}' if a == 'main' else f'{x:.1f} ({x - y:+.1f})'
            ch = sum(R[i][a]['pred'] != R[i]['main']['pred'] for i in ids) / len(ids)
            mp = sum(max(sm(R[i][a]['logits'])) for i in ids) / len(ids)
            P(f'| {NAME[a]} | {f(t_[0], m0[0])} | {f(t_[1], m0[1])} | {f(t_[2], m0[2])} | ' + ' | '.join(f(t_[3][t], m0[3][t]) for t in tasks) + f' | {100 * ch:.1f}% | {mp:.3f} |')
    ctl = [i for i in ids_all if 'other' in R[i]]
    P(f'\n## {title}：主要对比（总分差；按视频重采样 95% CI）\n')
    P('| 对比 | 题数 | 总分 | 回溯 | 实时 | 幻觉检测 |'); P('|---|---|---|---|---|---|')
    for a, b, ids in [('rec_rs', 'rec_two', ids_all), ('rec_rs', 'main', ids_all), ('rec_m_rs', 'main', ids_all), ('other_rs', 'other_two', ctl),
                      ('other_rs', 'main', ctl), ('rec_rs', 'other_rs', ctl), ('rec_two', 'other_two', ctl), ('rec_so', 'main', ids_all),
                      ('oldh', 'newh', [i for i in ids_all if 'oldh' in R[i]]), ('notime', 'rec', ids_all), ('shuf', 'rec', ids_all)]:
        ids = [i for i in ids if a in R[i] and b in R[i]]
        byv = collections.defaultdict(list)
        for i in ids: byv[R[i]['main']['video']].append(i)
        vids = list(byv); random.seed(0); bs = []
        for _ in range(1000):
            s = [i for v in random.choices(vids, k=len(vids)) for i in byv[v]]
            try:
                x = tot(s, a); y = tot(s, b); bs.append(x[0] - y[0])
            except ZeroDivisionError: pass
        bs.sort(); x = tot(ids, a); y = tot(ids, b)
        P(f'| {NAME[a]} − {NAME[b]} | {len(ids)} | {x[0] - y[0]:+.1f} [{bs[int(.025 * len(bs))]:+.1f}, {bs[int(.975 * len(bs))]:+.1f}] | {x[1] - y[1]:+.1f} | {x[2] - y[2]:+.1f} | {x[3]["HLD"] - y[3]["HLD"]:+.1f} |')

L = load(f'{D}/lvb_p*.jsonl'); O = load(f'{D}/ovo_p*.jsonl')
P(f'# ovo-21 分析（{D}）\nLVBench 题数 {sum("main" in v for v in L.values())}/1549，OVO 题数 {sum("main" in v for v in O.values())}/1468')
if L: lvb(L, 'LVBench')
if O: ovo(O, 'OVO-Bench')
txt = '\n'.join(OUT); open(f'{D}/analysis_r21.md', 'w').write(txt); print(txt)

