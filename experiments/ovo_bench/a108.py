"""ovo-108 analysis (CPU, no training): does the WeMM-Embedding-2B segment vector carry the answer, by storage? Cosine between group vectors and
question+option text vectors (ovo-101 template). Storage: 30s = 30-s segments unmerged; 30s_merged = 30-s segments merged by the segment-section rule
(m104lib.groups_for, at most 51 groups: whenever there are more, the adjacent pair with the fewest members merges; group vector = plain mean of the members'
WeMM vectors); 60s; 60s_merged (same rule, only videos > 51 min merge). Scores per option: U1 = max over all groups of cos(group, option text);
U2 = mean over the 3 groups with the highest cos(group, question text); K (LVBench only) = max over the groups whose time span overlaps the evidence
(ovo-101: start <= ev_b and end > ev_a; none -> the group whose centre is nearest). Right = correct option ranked first.
Other video: videos paired by length within a dataset (sorted by length, neighbours); the partner's segment vectors are taken by time proportion into
this video's segment slots (slot t <- partner segment floor(t * n_partner / n_own)), then grouped by the same rule, so group count and spans are the same;
K uses the own evidence groups. Bootstrap: 10,000 resamples of videos.
Check: 30s / K-best (the one segment overlapping the evidence most, as ovo-101 tbest_top) reproduces results/r101/cos_perq_2b.csv per question."""
import os, sys, json, glob, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--enc', default='results/r108/enc'); ap.add_argument('--only', default=''); ap.add_argument('--out', default='results/r108')
args = ap.parse_args()
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; rng = np.random.default_rng(108); GMAX = 51
def groups_for(nT):
    G = []
    for t in range(nT):
        G.append([t])
        while len(G) > GMAX:
            cs = [len(G[i]) + len(G[i + 1]) for i in range(len(G) - 1)]; g_ = int(np.argmin(cs)); G[g_] = G[g_] + G[g_ + 1]; del G[g_ + 1]
    return G
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}; LV = json.load(open(f'{B}/data/qsel51.json'))['videos']
QW = json.load(open(f'{B}/results/r107/qonly_train.json'))
ONLY = set(args.only.split(',')) if args.only else None
D = {}   # (set, vid) -> dict(seg={'30s': (spans, vecs), '60s': ...}, qs=[dict(qid, gt, nopt, tq, O, ev)])
for v in LV:
    if ONLY and v not in ONLY: continue
    z = np.load(f'{B}/results/r101/r83v/v/{v}.npz'); f60 = f'{B}/{args.enc}/lvb_{v}.npz'
    if not os.path.exists(f60): continue
    e = np.load(f60); qs = []
    for i, q in enumerate(z['qids']):
        x = QALL[int(q)]; qs.append(dict(qid=int(q), gt=int(x['gt']), nopt=4, tq=nrm(z['tq'][i].astype(np.float32)), O=nrm(z['tqo'][i].astype(np.float32)), ev=(float(x['ev_a']), float(x['ev_b'])), blind=-1, task=x['task']))
    D[('lvb', v)] = dict(seg={'30s': (z['tiles'], z['tile'].astype(np.float32)), '60s': (e['tiles60'], e['tile60'].astype(np.float32))}, qs=qs, n=int(z['tiles'][-1][1]))
for v in sorted(QW):
    if ONLY and v not in ONLY: continue
    f60 = f'{B}/{args.enc}/vm_{v}.npz'
    if not os.path.exists(f60): continue
    z = np.load(f'{B}/results/r106/tiles/{v}.npz'); e = np.load(f60); off = np.concatenate([[0], np.cumsum(e['nopt'])]); qs = []
    for i in range(len(e['qi'])):
        qs.append(dict(qid=f"{v}#{int(e['qi'][i])}", gt=int(e['gt'][i]), nopt=int(e['nopt'][i]), tq=nrm(e['tq'][i].astype(np.float32)), O=nrm(e['tqo'][off[i]:off[i + 1]].astype(np.float32)), ev=None, blind=int(e['blind'][i]), split=QW[v]['split']))
    D[('vm', v)] = dict(seg={'30s': (z['tiles'], z['tile'].astype(np.float32)), '60s': (e['tiles60'], e['tile60'].astype(np.float32))}, qs=qs, n=int(z['tiles'][-1][1]))
PART = {}
for ds in ('lvb', 'vm'):
    ks = sorted([k for k in D if k[0] == ds], key=lambda k: (D[k]['n'], k[1]))
    for i in range(0, len(ks) - 1, 2): PART[ks[i]] = ks[i + 1]; PART[ks[i + 1]] = ks[i]
    if len(ks) % 2: PART[ks[-1]] = ks[-2] if len(ks) > 1 else None
STO = [('30s', '30s', False), ('30s_merged', '30s', True), ('60s', '60s', False), ('60s_merged', '60s', True)]
rows = []; ng_info = {}
for k, d in D.items():
    p = PART.get(k)
    for sn, base, merge in STO:
        sp, V = d['seg'][base]; nT = len(V); G = groups_for(nT) if merge else [[t] for t in range(nT)]
        span = np.array([(sp[g[0]][0], sp[g[-1]][1]) for g in G], float)
        gv = lambda W: nrm(np.stack([W[g].mean(0) for g in G]))
        Gown = gv(V)
        if p is not None:
            Vp = D[p]['seg'][base][1]; idx = np.minimum((np.arange(nT) * len(Vp) / nT).astype(int), len(Vp) - 1); Goth = gv(Vp[idx])
        ng_info.setdefault((k[0], sn), []).append(len(G))
        for q in d['qs']:
            r = dict(set=k[0], vid=k[1], qid=q['qid'], storage=sn, ngroups=len(G), nopt=q['nopt'], blind=q['blind'], split=q.get('split', 'lvb'))
            hit = None
            if q['ev'] is not None:
                ea, eb = q['ev']; hit = (span[:, 0] <= eb) & (span[:, 1] > ea)
                if not hit.any(): hit = np.zeros(len(G), bool); hit[int(np.argmin(np.abs(span.mean(1) - (ea + eb) / 2)))] = True
                ov = np.clip(np.minimum(span[:, 1], eb) - np.maximum(span[:, 0], ea), 0, None); bi = int(np.argmax(np.where(hit, ov + 1e-6, -1)))
            for who, Gm in (('own', Gown), ('other', Goth if p is not None else None)):
                if Gm is None: continue
                S = Gm @ q['O'].T; sq = Gm @ q['tq']; top3 = np.argsort(-sq)[:min(3, len(G))]
                r[f'U1_{who}'] = int(np.argmax(S.max(0)) == q['gt']); r[f'U2_{who}'] = int(np.argmax(S[top3].mean(0)) == q['gt'])
                if hit is not None:
                    r[f'K_{who}'] = int(np.argmax(S[hit].max(0)) == q['gt']); r[f'Kbest_{who}'] = int(np.argmax(S[bi]) == q['gt'])
                    if who == 'own': r['U2_top3_has_evidence'] = int(hit[top3].any()); r['n_hit'] = int(hit.sum())
            rows.append(r)
df = pd.DataFrame(rows); os.makedirs(f'{B}/{args.out}', exist_ok=True); df.to_csv(f'{B}/{args.out}/a108_perq.csv', index=False)
L = []; P = L.append
def boot(sub, a, b):
    vids = sorted(sub.vid.unique()); per = sub.groupby('vid').apply(lambda g: pd.Series(dict(d=(g[a] - g[b]).sum(), n=len(g)))).loc[vids]
    dd, nn = per.d.values, per.n.values; bs = []
    for _ in range(10000):
        ix = rng.integers(0, len(vids), len(vids)); bs.append(100 * dd[ix].sum() / nn[ix].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{100 * dd.sum() / nn.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]'
GRP = [('LVBench 全部', lambda x: x.set == 'lvb', ('U1', 'U2', 'K')), ('VideoMarathon 必须看视频', lambda x: (x.set == 'vm') & (x.blind == 0), ('U1', 'U2')),
       ('VideoMarathon 全部选择题', lambda x: x.set == 'vm', ('U1', 'U2'))]
SN = {'30s': '30 秒段，不合并', '30s_merged': '30 秒段，合并到最多 51 组', '60s': '60 秒段，不合并', '60s_merged': '60 秒段，合并到最多 51 组'}
MN = {'U1': '位置未知：所有组里取最大', 'U2': '位置未知：问题最像的 3 组取平均', 'K': '位置已知：与证据重叠的组里取最大'}
P('## 主表：正确选项排第一的比例（本视频的组 / 别的视频的组 / 差值 百分点 [95% 按视频自助] / 只有本视频对 · 只有别的视频对 的题数）'); P('')
for gl, gf, ms in GRP:
    s0 = df[gf(df) & (df.storage == '30s')]
    if not len(s0): continue
    P(f"### {gl}（{s0.vid.nunique()} 个视频，{len(s0)} 题，随机猜中 {100 * (1 / s0.nopt).mean():.1f}%）"); P('')
    P('| 存法 | 打分 | 平均组数 | 本视频 | 别的视频 | 差值 | 只有本视频对 / 只有别的视频对 |'); P('|---|---|---|---|---|---|---|')
    for sn, _, _ in STO:
        s = df[gf(df) & (df.storage == sn)]
        for m in ms:
            a = s[f'{m}_own']
            if f'{m}_other' not in s or s[f'{m}_other'].isna().all(): P(f"| {SN[sn]} | {MN[m]} | {s.groupby('vid')['ngroups'].first().mean():.1f} | {int(a.sum())}（{100 * a.mean():.1f}%） | — | — | — |"); continue
            b = s[f'{m}_other']
            P(f"| {SN[sn]} | {MN[m]} | {s.groupby('vid')['ngroups'].first().mean():.1f} | {int(a.sum())}（{100 * a.mean():.1f}%） | {int(b.sum())}（{100 * b.mean():.1f}%） | {boot(s, f'{m}_own', f'{m}_other')} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |")
    P('')
lv = df[(df.set == 'lvb')]
if len(lv):
    P('### LVBench：问题最像的 3 组里有与证据重叠的组的比例（位置未知时找对位置的比例）'); P('')
    for sn, _, _ in STO:
        s = lv[lv.storage == sn]; P(f"- {SN[sn]}：{int(s.U2_top3_has_evidence.sum())}/{len(s)}（{100 * s.U2_top3_has_evidence.mean():.1f}%），每题平均与证据重叠的组数 {s.n_hit.mean():.2f}，平均组数 {s.groupby('vid')['ngroups'].first().mean():.1f}")
    s = lv[lv.storage == '30s']; r101 = pd.read_csv(f'{B}/results/r101/cos_perq_2b.csv').set_index('qid')
    m = r101.loc[s.qid.values, 'tbest_top'].values; ours = s.Kbest_own.values
    P(''); P(f"- 核对 ovo-101：30 秒段、只取与证据重叠最多的那一段（ovo-101 的 tbest_top）本视频答对 {int(ours.sum())}/{len(s)}（{100 * ours.mean():.1f}%），ovo-101 同一批题 {int(m.sum())}（{100 * m.mean():.1f}%），逐题一致 {int((ours == m).sum())}/{len(s)}")
    for sn, _, _ in STO:
        s = lv[lv.storage == sn]; P(f"  - {SN[sn]}：只取与证据重叠最多的那一组 本视频 {int(s.Kbest_own.sum())}（{100 * s.Kbest_own.mean():.1f}%）" + (f"，别的视频 {int(s.Kbest_other.sum())}（{100 * s.Kbest_other.mean():.1f}%）" if 'Kbest_other' in s else ''))
vm = df[(df.set == 'vm') & (df.storage == '30s')]
if len(vm):
    P(''); P(f"- VideoMarathon 题数：训练 {int((vm.split == 'train').sum())}（必须看视频 {int(((vm.split == 'train') & (vm.blind == 0)).sum())}），验证 {int((vm.split == 'val').sum())}（必须看视频 {int(((vm.split == 'val') & (vm.blind == 0)).sum())}）")
open(f'{B}/{args.out}/an108_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
