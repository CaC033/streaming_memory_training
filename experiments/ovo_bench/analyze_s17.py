
import json, glob, collections, random, math, re, sys, os
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/'
L = collections.defaultdict(dict); task = {}; vid = {}; GT = {}; parts = collections.defaultdict(set)
for f in sorted(glob.glob(R + 'results/lvb_s17/kf4_p*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') != 'q': continue
        L[r['reading']][r['id']] = r; task[r['id']] = r['task']; vid[r['id']] = r['video']; GT[r['id']] = r['gt']; parts[f].add(r['video'])
print('readings', {k: len(v) for k, v in L.items()}, 'videos', len(set(vid.values())))
AGG = {'event understanding', 'temporal grounding', 'summarization'}
ids = sorted(set(L['main']) & set(L['rec']) & set(L['rec_m']) & set(L['hr_m'])); oth = sorted(set(ids) & set(L['other_m']) & set(L['other']))
agg = [i for i in ids if task[i] in AGG]; det = [i for i in ids if task[i] not in AGG]
byv = collections.defaultdict(list)
for i in ids: byv[vid[i]].append(i)
VS = sorted(byv)
def boot(d, sub, B=2000, seed=0):
    ss = set(sub); per = {}
    for v in VS:
        q = [i for i in byv[v] if i in ss]
        if q: per[v] = (sum(d[i] for i in q), len(q))
    vs = sorted(per); rng = random.Random(seed); out = []
    for _ in range(B):
        sm = [per[rng.choice(vs)] for _ in vs]; out.append(100 * sum(x for x, _ in sm) / sum(y for _, y in sm))
    out.sort(); return 100 * sum(x for x, _ in per.values()) / sum(y for _, y in per.values()), out[int(.025 * B)], out[int(.975 * B)]
def acc(k, sub): return 100 * sum(L[k][i]['correct'] for i in sub) / max(1, len(sub))
def f3(t): return '%+5.1f [%+4.1f,%+4.1f]' % t
print('questions', len(ids), 'aggregation', len(agg), 'detail', len(det), '| with other-video record', len(oth))
print('\nACCURACY (all / aggregation / detail)')
for k in ['main', 'rec', 'rec_m', 'hr_m', 'other', 'other_m']:
    sub = ids if k not in ('other', 'other_m') else oth
    print('  %-8s n=%4d  %5.1f / %5.1f / %5.1f' % (k, len(sub), acc(k, sub), acc(k, [i for i in sub if task[i] in AGG]), acc(k, [i for i in sub if task[i] not in AGG])))
print('\nMINUS VISUAL ONLY (main): all | aggregation | detail  (video-clustered bootstrap 95% CI)')
for k in ['rec', 'rec_m', 'hr_m']:
    d = {i: L[k][i]['correct'] - L['main'][i]['correct'] for i in ids}
    print('  %-8s %s | %s | %s' % (k, f3(boot(d, ids)), f3(boot(d, agg)), f3(boot(d, det))))
oa = [i for i in oth if task[i] in AGG]; od = [i for i in oth if task[i] not in AGG]
print('\nCONTENT CONTROL on %d questions (%d videos) that have an other-video record' % (len(oth), len({vid[i] for i in oth})))
for a, b in [('rec', 'main'), ('other', 'main'), ('rec', 'other'), ('rec_m', 'main'), ('other_m', 'main'), ('rec_m', 'other_m')]:
    d = {i: L[a][i]['correct'] - L[b][i]['correct'] for i in oth}
    print('  %-8s - %-8s %s | %s | %s' % (a, b, f3(boot(d, oth)), f3(boot(d, oa)), f3(boot(d, od))))
print('\nPER TYPE (n, main, rec_m-main, rec-main, other_m-main on its subset)')
for t in sorted(set(task[i] for i in ids)):
    s = [i for i in ids if task[i] == t]; so = [i for i in oth if task[i] == t]
    print('  %-28s n=%3d main %5.1f  same-budget %+5.1f  +2K %+5.1f  other same-budget %+5.1f (n=%d)' % (t, len(s), acc('main', s), acc('rec_m', s) - acc('main', s), acc('rec', s) - acc('main', s), acc('other_m', so) - acc('main', so), len(so)))
def lsm(x):
    m = max(x); s = math.log(sum(math.exp(v - m) for v in x)); return [v - m - s for v in x]
def pm(k, i): return math.exp(max(lsm(L[k][i]['logits'])))
print('\nPICK MORE CONFIDENT (threshold 0, fixed in advance): answer from the record reading if its top probability is higher than visual-only')
for o, sub in [('rec_m', ids), ('rec', ids), ('other_m', oth)]:
    d = {i: (L[o][i]['correct'] if pm(o, i) > pm('main', i) else L['main'][i]['correct']) - L['main'][i]['correct'] for i in sub}
    s_a = [i for i in sub if task[i] in AGG]; s_d = [i for i in sub if task[i] not in AGG]
    print('  %-8s %s | %s | %s   (uses record on %.0f%%)' % (o, f3(boot(d, sub)), f3(boot(d, s_a)), f3(boot(d, s_d)), 100 * sum(pm(o, i) > pm('main', i) for i in sub) / len(sub)))
print('\nANSWER CHANGES vs main: own same-budget %.1f%%, other same-budget %.1f%% (on other subset own %.1f%%)' % (
    100 * sum(L['rec_m'][i]['pred'] != L['main'][i]['pred'] for i in ids) / len(ids), 100 * sum(L['other_m'][i]['pred'] != L['main'][i]['pred'] for i in oth) / max(1, len(oth)),
    100 * sum(L['rec_m'][i]['pred'] != L['main'][i]['pred'] for i in oth) / max(1, len(oth))))
for k in ['rec_m', 'rec']:
    b = sum(L['main'][i]['correct'] and L[k][i]['correct'] for i in ids); om = sum(L['main'][i]['correct'] and not L[k][i]['correct'] for i in ids)
    ok = sum(L[k][i]['correct'] and not L['main'][i]['correct'] for i in ids); ne = len(ids) - b - om - ok
    print('  %-6s both %d, only visual %d, only with record %d, neither %d; base-correct kept %.1f%%' % (k, b, om, ok, ne, 100 * b / (b + om)))
# reference: ovo-03 store A and ovo-12 high-res record runs (other runs; different per-video seeds)
ref = {}
for f in glob.glob(R + 'results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(R + 'results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q' and r.get('reading', 'main') == 'main': ref.setdefault(r['id'], r)
c_ = [i for i in ids if i in ref]
print('\nCROSS-RUN: store A ovo-03 on the same %d q: %.1f (this run main %.1f), same prediction %.1f%%' % (len(c_), 100 * sum(ref[i]['correct'] for i in c_) / max(1, len(c_)), acc('main', c_), 100 * sum(ref[i]['pred'] == L['main'][i]['pred'] for i in c_) / max(1, len(c_))))
# cost and records
recs = [json.load(open(f)) for f in glob.glob(R + 'results/lvb_s17/rec/*.json')]
vs_ = sum(x['video_s'] for x in recs); ne = sum(x['n_events'] for x in recs)
print('\nRECORDS %d videos, %.1f h video; events %d (mean %.1f s); per video second: write %.3f, merge %.3f, decode(CPU) %.3f, whole run (stream+write+readings) %.3f GPU s' % (
    len(recs), vs_ / 3600, ne, vs_ / max(1, ne), sum(x['write_s'] for x in recs) / vs_, sum(x['merge_s'] for x in recs) / vs_, sum(x['decode_s'] for x in recs) / vs_, sum(x['total_s'] for x in recs) / vs_))
print('  generated tokens per event %.0f, visual tokens per event %.0f, writes hitting the limit %d, record tokens median %d' % (
    sum(x['write_gen_tok'] for x in recs) / ne, sum(x['write_video_tok'] for x in recs) / ne, sum(x['write_hit_limit'] for x in recs), sorted(x['record_tok'] for x in recs)[len(recs) // 2]))
import subprocess
g = collections.Counter()
for f in glob.glob(R + 'logs/s17_*_%s.out' % (sys.argv[1] if len(sys.argv) > 1 else '*')):
    for l in open(f):
        if l.startswith('NVIDIA'): g[l.strip()] += 1
print('GPU types', dict(g))

