"""Analysis for ovo-36 / ovo-37: accuracy, paired differences with video-clustered bootstrap CIs (2,000 resamples, seed 0),
four-cell tables, flip rates, breakdowns. Usage: python analyze_rc.py r36.jsonl r37.jsonl matrix.csv outprefix"""
import sys, json, re, numpy as np, pandas as pd
def load(f):
    R = [json.loads(l) for l in open(f)]; E = [r for r in R if 'error' in r]; R = [r for r in R if 'error' not in r]
    seen = {}; [seen.__setitem__(r['id'], r) for r in R]; return list(seen.values()), E
def boot(df, col_a, col_b=None, B=2000, seed=0):
    """mean of (a - b) (or a) over questions; CI by resampling videos."""
    x = df[col_a].astype(float) - (df[col_b].astype(float) if col_b else 0)
    g = pd.DataFrame({'v': df.video.values, 'x': x.values}).groupby('v').x.agg(['sum', 'count'])
    s, n = g['sum'].values, g['count'].values; rng = np.random.default_rng(seed); k = len(g)
    bs = [s[i].sum() / n[i].sum() for i in (rng.integers(0, k, k) for _ in range(B))]
    return 100 * x.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
def fmt(t, sign=True): m, lo, hi = t; f = '{:+.1f}' if sign else '{:.1f}'; return (f + ' [' + f + ', ' + f + ']').format(m, lo, hi)
def four(df, a, b):
    A, Bc = df[a].astype(bool), df[b].astype(bool)
    return dict(both=int((A & Bc).sum()), only_a=int((A & ~Bc).sum()), only_b=int((~A & Bc).sum()), neither=int((~A & ~Bc).sum()),
                w2r=f"{int((~A & Bc).sum())}/{int((~A).sum())} ({100 * (~A & Bc).sum() / max(1, (~A).sum()):.1f}%)",
                r2w=f"{int((A & ~Bc).sum())}/{int(A.sum())} ({100 * (A & ~Bc).sum() / max(1, A.sum()):.1f}%)")
STOP = set('the a an of to in on at for and or is are was were be been it its this that with by from as into what which who whom whose when where why how does do did video person people man woman there their they he she his her them about after before during than then some any most more one two three not no yes'.split())
def cwords(s): return [w for w in re.findall(r'[a-z]+', s.lower()) if len(w) >= 3 and w not in STOP]
def hit(opt, texts):
    w = set(cwords(opt))
    if not w: return np.nan
    return max(len(w & set(cwords(t))) / len(w) for t in texts) if texts else 0.0

def kind3(k): return 'count' if str(k).startswith('count') else ('ordinal/order' if k in ('ordinal_nth', 'order_sequence') else 'other')
def a36(rows, M, out):
    L = []
    for r in rows:
        x = dict(id=r['id'], grp=r['grp'], video=r['video'], task=r['task'], gt=r['gt'])
        for nm, s in r['res'].items():
            x[nm] = int(np.argmax(s) == r['gt']); srt = sorted([v for i, v in enumerate(s) if i != r['gt']])
            x[nm + '_m'] = s[r['gt']] - srt[-1]
        opts = M.loc[r['id'], 'options'].split(' | ')
        for key, nm in [('cap_a', 'cap'), ('desc_b', 'qaware'), ('desc_c', 'qaware_other'), ('rep_a', 'cap_regen')]:
            if key in r:
                h = [hit(o, r[key]) for o in opts]; hg = h[r['gt']]; hw = [v for i, v in enumerate(h) if i != r['gt'] and not np.isnan(v)]
                x[nm + '_hit'] = (np.nan if np.isnan(hg) else int(hg >= 0.5 and all(hg > v for v in hw)))
        x['kind'] = kind3(M.loc[r['id'], 'kind']); x['len_b'] = np.mean([len(t.split()) for t in r['desc_b']]); x['len_a'] = np.mean([len(t.split()) for t in r['cap_a']])
        x['len_c'] = np.mean([len(t.split()) for t in r['desc_c']])
        L.append(x)
    D = pd.DataFrame(L); W = []
    conds = ['q_only', 'cap', 'cap_regen', 'qaware', 'qaware_other']
    names = {'q_only': '(d) 只给问题', 'cap': '(a) 已存不看问题描述', 'cap_regen': "(a′) 本流程重写的不看问题描述", 'qaware': '(b) 看到问题写的描述', 'qaware_other': '(c) 别的视频片段 + 同一问题写的描述'}
    W.append('### 正确率（95% 区间按视频重采样）\n\n| 条件 | ' + ' | '.join(f'{g}（{(D.grp == g).sum()} 题，{D[D.grp == g].video.nunique()} 视频）' for g in ['D2', 'right']) + ' |\n|---|---|---|')
    for c_ in conds:
        W.append(f'| {names[c_]} | ' + ' | '.join((fmt(boot(D[(D.grp == g) & D[c_].notna()], c_), False) + f' (n={int(D[(D.grp == g)][c_].notna().sum())})') if D[D.grp == g][c_].notna().any() else '—' for g in ['D2', 'right']) + ' |')
    W.append('\n### 配对差（百分点）\n\n| 差 | D2 | right |\n|---|---|---|')
    for a, b in [('qaware', 'cap_regen'), ('qaware', 'cap'), ('qaware', 'qaware_other'), ('cap_regen', 'cap'), ('cap', 'q_only'), ('qaware', 'q_only'), ('qaware_other', 'q_only'), ('qaware_other', 'cap')]:
        cells = []
        for g in ['D2', 'right']:
            s = D[(D.grp == g) & D[a].notna() & D[b].notna()]
            cells.append(fmt(boot(s, a, b)) + f' (n={len(s)})' if len(s) else '—')
        W.append(f'| {names[a]} − {names[b]} | ' + ' | '.join(cells) + ' |')
    W.append('\n### 四格表\n\n| 组 | 比较 (A vs B) | 两者都对 | 只 A 对 | 只 B 对 | 都错 | B 相对 A 错→对 | B 相对 A 对→错 |\n|---|---|---|---|---|---|---|---|')
    for g in ['D2', 'right']:
        for a, b in [('cap_regen', 'qaware'), ('cap', 'qaware'), ('qaware_other', 'qaware'), ('cap', 'cap_regen'), ('q_only', 'qaware_other')]:
            s = D[(D.grp == g) & D[a].notna() & D[b].notna()]
            if len(s) == 0: continue
            f = four(s, a, b); W.append(f"| {g} | {names[a]} vs {names[b]} | {f['both']} | {f['only_a']} | {f['only_b']} | {f['neither']} | {f['w2r']} | {f['r2w']} |")
    W.append('\n### 按题型（D2；题数 < 30 暂定）\n\n| 题型 | n | (a′) | (b) | (c) | (b)−(a′) | (b)−(c) |\n|---|---|---|---|---|---|---|')
    for k, s in D[D.grp == 'D2'].groupby('kind'):
        W.append(f"| {k}{'（暂定）' if len(s) < 30 else ''} | {len(s)} | {100 * s.cap_regen.mean():.1f} | {100 * s.qaware.mean():.1f} | {100 * s.qaware_other.mean():.1f} | {fmt(boot(s, 'qaware', 'cap_regen'))} | {fmt(boot(s, 'qaware', 'qaware_other'))} |")
    W.append('\n### 描述里出现正确选项（实词规则重写版：正确选项 ≥50% 实词出现在某段描述里且高于所有错误选项；数字选项不计）\n\n| 条件 | D2 | right |\n|---|---|---|')
    for c_ in ['cap', 'cap_regen', 'qaware', 'qaware_other']:
        col = c_ + '_hit'
        if col not in D: continue
        W.append(f'| {names[c_]} | ' + ' | '.join(f"{100 * D[(D.grp == g)][col].mean():.1f}% (n={int(D[(D.grp == g)][col].notna().sum())})" if D[D.grp == g][col].notna().any() else '—' for g in ['D2', 'right']) + ' |')
    W.append('\n### 平均余量（正确选项得分 − 最高错误选项得分）与描述长度（词）\n\n| 组 | ' + ' | '.join(names[c_] for c_ in conds) + ' | 词数 a / b / c |\n|---|---|---|---|---|---|---|')
    for g in ['D2', 'right']:
        s = D[D.grp == g]; W.append(f'| {g} | ' + ' | '.join(f"{s[c_ + '_m'].mean():+.2f}" if (c_ + '_m') in s and s[c_ + '_m'].notna().any() else '—' for c_ in conds) + f' | {s.len_a.mean():.0f} / {s.len_b.mean():.0f} / {s.len_c.mean():.0f} |')
    D.to_csv(out + '_r36_perq.csv', index=False); return D, '\n'.join(W)

def a37(rows, M, idx, out):
    L = []
    for r in rows:
        x = dict(id=r['id'], grp=r['grp'], video=r['video'], task=r['task'], gt=r['gt'], clip=r['clip'][1] - r['clip'][0], frames=r['frames'])
        for nm, s in r['res'].items():
            x[nm] = int(np.argmax(s) == r['gt']); x[nm + '_pick'] = int(np.argmax(s)); srt = sorted([v for i, v in enumerate(s) if i != r['gt']]); x[nm + '_m'] = s[r['gt']] - srt[-1]
        x['ntok_none'], x['ntok_own'], x['ntok_other'] = r['ntok']['none'], r['ntok']['own'], r['ntok']['other']
        x['atok_own'], x['atok_other'] = r['natok']['own'], r['natok']['other']
        x['rms_own'] = idx[f"{r['id']}_own"]['rms']; x['rms_other'] = idx[f"{r['id']}_other"]['rms']
        x['pad_own'] = idx[f"{r['id']}_own"]['padded']; x['pad_other'] = idx[f"{r['id']}_other"]['padded']
        L.append(x)
    D = pd.DataFrame(L); D['tgt'] = D.grp.isin(['D2', 'noclip']); W = []
    G = [('目标组（难题二 + 没有片段结果）', D[D.tgt]), ('难题二', D[D.grp == 'D2']), ('没有片段结果', D[D.grp == 'noclip']), ('答对组（配对抽样）', D[D.grp == 'right'])]
    W.append('### 正确率（95% 区间按视频重采样）\n\n| 组 | n（视频） | 无声音 | 自己音轨 | 别的视频音轨 |\n|---|---|---|---|---|')
    for nm, s in G: W.append(f'| {nm} | {len(s)}（{s.video.nunique()}） | ' + ' | '.join(fmt(boot(s, c_), False) for c_ in ['none', 'own', 'other']) + ' |')
    W.append('\n### 配对差（百分点）\n\n| 组 | 自己 − 别的 | 自己 − 无声音 | 别的 − 无声音 |\n|---|---|---|---|')
    for nm, s in G: W.append(f'| {nm} | ' + ' | '.join(fmt(boot(s, a, b)) for a, b in [('own', 'other'), ('own', 'none'), ('other', 'none')]) + ' |')
    W.append('\n### 四格表\n\n| 组 | 比较 (A vs B) | 两者都对 | 只 A 对 | 只 B 对 | 都错 | B 相对 A 错→对 | B 相对 A 对→错 |\n|---|---|---|---|---|---|---|---|')
    for nm, s in G:
        for a, b in [('other', 'own'), ('none', 'own'), ('none', 'other')]:
            f = four(s, a, b); W.append(f"| {nm} | {a} vs {b} | {f['both']} | {f['only_a']} | {f['only_b']} | {f['neither']} | {f['w2r']} | {f['r2w']} |")
    W.append('\n### 所选选项改变的比例（不论对错）\n\n| 组 | 自己 vs 无 | 别的 vs 无 | 自己 vs 别的 |\n|---|---|---|---|')
    for nm, s in G: W.append(f"| {nm} | {100 * (s.own_pick != s.none_pick).mean():.1f}% | {100 * (s.other_pick != s.none_pick).mean():.1f}% | {100 * (s.own_pick != s.other_pick).mean():.1f}% |")
    W.append('\n### 按题目类别（目标组；< 30 题暂定）\n\n| 类别 | n | 无 | 自己 | 别的 | 自己 − 别的 |\n|---|---|---|---|---|---|')
    for k, s in D[D.tgt].groupby('task'):
        W.append(f"| {k}{'（暂定）' if len(s) < 30 else ''} | {len(s)} | {100 * s.none.mean():.1f} | {100 * s.own.mean():.1f} | {100 * s.other.mean():.1f} | {fmt(boot(s, 'own', 'other'))} |")
    q = D[(D.rms_own >= 0.003) & (D.rms_other >= 0.003)]
    W.append(f"\n### 音量检查\n- 自己音轨 RMS < 0.003（近乎静音）：{int((D.rms_own < 0.003).sum())} 题；别的音轨 < 0.003：{int((D.rms_other < 0.003).sum())} 题；补零：自己 {int((D.pad_own > 0).sum())}、别的 {int((D.pad_other > 0).sum())} 题。")
    for nm, s in [('目标组', q[q.tgt]), ('答对组', q[q.grp == 'right'])]: W.append(f"- 去掉任一近乎静音后，{nm} {len(s)} 题：自己 − 别的 {fmt(boot(s, 'own', 'other'))}；自己 − 无 {fmt(boot(s, 'own', 'none'))}")
    W.append(f"- 声音 token：自己 = 别的 的题 {int((D.atok_own == D.atok_other).sum())}/{len(D)}；中位 {int(D.atok_own.median())}；总 token 中位 无/自己/别的 = {int(D.ntok_none.median())}/{int(D.ntok_own.median())}/{int(D.ntok_other.median())}")
    D.to_csv(out + '_r37_perq.csv', index=False); return D, '\n'.join(W)
