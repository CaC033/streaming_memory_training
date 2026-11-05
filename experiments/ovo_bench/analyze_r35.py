"""ovo-35 analysis (pre-registered in reports/_35_PREREG_option_shuffle_prior.md). Usage: python3 analyze_r35.py results/r35"""
import json, glob, sys, collections, numpy as np
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
from rc_stats import *
D = sys.argv[1]; Q = {q['id']: q for q in json.load(open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/rc/q35.json'))}
R = {}
for f in sorted(glob.glob(D + '/p*.jsonl')):
    for l in open(f): r = json.loads(l); R.setdefault(r['id'], r)
rows = []
for i, r in R.items():
    q = Q[i]; P = r['perms']; o = dict(id=i, video=r['video'], grp=r['grp'], gt=r['gt'], saved=q['EV1_p'], saved_qo=q['QO_p'], roundtrip=r['roundtrip'])
    for src in ('clip', 'qo'):
        lp = np.full((3, 4), np.nan)
        for k, (name, perm) in enumerate(P.items()):
            v = r['res'][f'{src}:{name}']; j = int(np.argmax(v))
            o[f'{src}_{name}_letter'] = j; o[f'{src}_{name}_text'] = perm[j]          # text = original option index
            for jj in range(4): lp[k, perm[jj]] = v[jj]
        o[f'{src}_avg_text'] = int(np.argmax(lp.mean(0)))
    rows.append(o)
print('questions', len(rows), collections.Counter(o['grp'] for o in rows), 'roundtrip ok', sum(o['roundtrip'] for o in rows))
G = ['D1', 'D2', 'right']
def sel(g): return [o for o in rows if o['grp'] == g]
print('\n## 1 可复现性：原顺序重跑 vs 已存的片段选择 / 只给问题选择')
for g in G:
    s = sel(g); print(g, len(s), '片段一致 %.1f%%' % (100 * np.mean([o['clip_orig_text'] == o['saved'] for o in s])), '只给问题一致 %.1f%%' % (100 * np.mean([o['qo_orig_text'] == o['saved_qo'] for o in s])))
print('\n## 2 正确率（%）与配对差（排列 − 原顺序，按视频重采样）')
for g in G:
    s = sel(g); v = [o['video'] for o in s]
    acc = {k: np.array([o[f'clip_{k}_text'] == o['gt'] for o in s]) for k in ('orig', 'p1', 'p2', 'avg')}
    acc['avg'] = np.array([o['clip_avg_text'] == o['gt'] for o in s])
    qacc = {k: np.array([o[f'qo_{k}_text'] == o['gt'] for o in s]) for k in ('orig', 'p1', 'p2')}
    print(f"{g} n={len(s)} 片段: 原 {100*acc['orig'].mean():.1f} 排列一 {100*acc['p1'].mean():.1f} 排列二 {100*acc['p2'].mean():.1f} 排列平均 {100*acc['avg'].mean():.1f} | 只给问题: 原 {100*qacc['orig'].mean():.1f} 一 {100*qacc['p1'].mean():.1f} 二 {100*qacc['p2'].mean():.1f}")
    for k in ('p1', 'p2', 'avg'):
        print(f"   片段 {k} − 原: {fmt(boot_diff(acc['orig'], acc[k], v))}  四格 {four(acc['orig'], acc[k])}")
    for k in ('p1', 'p2'):
        print(f"   只给问题 {k} − 原: {fmt(boot_diff(qacc['orig'], qacc[k], v))}")
def follow(s, src, ref_text, ref_letter):
    """pooled over two permutations: share picking same text / same letter as reference / other."""
    t = l = n = 0
    for o in s:
        for k in ('p1', 'p2'):
            n += 1; t += o[f'{src}_{k}_text'] == ref_text(o); l += o[f'{src}_{k}_letter'] == ref_letter(o)
    return n, t, l
def pr(lbl, x):
    n, t, l = x
    if n == 0: print(f'   {lbl}: n=0'); return
    print(f'   {lbl}: n={n//2} 题×2 排列，同文字 {100*t/n:.1f}%，同字母 {100*l/n:.1f}%，其他 {100*(n-t-l)/n:.1f}%（随机 25/25/50）' + ('，暂定' if n // 2 < 30 else ''))
print('\n## 3 打乱后跟着文字还是字母（两种排列合计）')
for g in G + ['D1+D2']:
    s = [o for o in rows if (o['grp'] == g or (g == 'D1+D2' and o['grp'] in ('D1', 'D2')))]
    print(g)
    W = [o for o in s if o['clip_orig_text'] != o['gt']]; C = [o for o in s if o['clip_orig_text'] == o['gt']]
    pr('片段原顺序答错，相对原错选', follow(W, 'clip', lambda o: o['clip_orig_text'], lambda o: o['clip_orig_letter']))
    pr('片段原顺序答对，相对原选择', follow(C, 'clip', lambda o: o['clip_orig_text'], lambda o: o['clip_orig_letter']))
    WP = [o for o in W if o['clip_orig_text'] == o['qo_orig_text']]
    pr('原错选 = 只给问题的选择（先验拉走），相对原错选', follow(WP, 'clip', lambda o: o['clip_orig_text'], lambda o: o['clip_orig_letter']))
    WN = [o for o in W if o['clip_orig_text'] != o['qo_orig_text']]
    pr('原错选 ≠ 只给问题的选择，相对原错选', follow(WN, 'clip', lambda o: o['clip_orig_text'], lambda o: o['clip_orig_letter']))
    pr('片段答错的题，片段打乱后 相对只给问题原选择', follow(W, 'clip', lambda o: o['qo_orig_text'], lambda o: o['qo_orig_letter']))
    pr('只给问题本身，相对只给问题原选择', follow(s, 'qo', lambda o: o['qo_orig_text'], lambda o: o['qo_orig_letter']))
    # wrong picks under shuffle that equal the QO pick under the SAME order (text) vs the QO original letter
    n = t = l = 0; ex = 0.0
    for o in s:
        for k in ('p1', 'p2'):
            if o[f'clip_{k}_text'] == o['gt']: continue
            n += 1; t += o[f'clip_{k}_text'] == o[f'qo_{k}_text']; l += o[f'clip_{k}_letter'] == o['qo_orig_letter']; ex += (o[f'qo_{k}_text'] != o['gt']) / 3
    print(f'   打乱后的片段错选：等于同一排列下只给问题所选文字 {100*t/max(n,1):.1f}%，等于只给问题原字母 {100*l/max(n,1):.1f}%（n={n} 个错选；文字的随机期望 {100*ex/max(n,1):.1f}%，字母约 25%）')
