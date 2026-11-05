"""ovo-46 analysis (rules frozen in reports/_46_PREREG_timestamp_anchors.md). CIs: video-cluster bootstrap, 2,000 resamples, seed 13."""
import json, glob, os, sys, collections
import numpy as np
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; OB = E + '/ovo_bench'
RD = sys.argv[1] if len(sys.argv) > 1 else OB + '/results/r46'
NB = 2000
ww = {d['id']: d for d in json.load(open(OB + '/analysis_ideation12/gate_ww/ww_rows.json'))}
sub = json.load(open(OB + '/analysis_ideation12/gate_ww/subset_lostrate.json'))
Q = {}
for l in open(OB + '/data/lvb_full_stream.jsonl'):
    x = json.loads(l)
    if x['video_rel'] in sub: Q[x['id']] = x
R = collections.defaultdict(dict); VR = []; NA = collections.Counter()
for f in sorted(glob.glob(RD + '/p*.jsonl')) + sorted(glob.glob(RD + '/full*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get('kind') == 'video': VR.append(r); continue
        if r.get('kind') != 'q': continue
        if r['reading'].endswith('_na'): NA[r['reading']] += 1; R[r['id']][r['reading']] = None; continue
        R[r['id']][r['reading']] = r
def P(*a): print(*a); sys.stdout.flush()
P('question rows', len(R), 'of', len(Q), '| na rows', dict(NA))
# reference: original grouped store A (lvb_main + lvb_topup) and full KV
REF = collections.defaultdict(dict)
for nm, pat in (('storeA_orig', 'store_use_b0_M8192_p*.jsonl'), ('full_orig', 'full_use_b0_M8192_p*.jsonl')):
    for d in ('lvb_main', 'lvb_topup'):
        for f in glob.glob(f'{OB}/results/{d}/{pat}'):
            for l in open(f):
                try: r = json.loads(l)
                except Exception: continue
                if r.get('kind') == 'q' and r.get('reading') == 'main' and r['id'] in Q and not r.get('nogroup'): REF[r['id']][nm] = r['logits']
def margin(lg, gt): lg = np.array(lg, float); o = np.delete(lg, gt); return float(lg[gt] - o.max())
rows = []
for i, x in Q.items():
    d = ww[i]; rr = R.get(i, {})
    row = dict(id=i, video=x['video_rel'], task=x['task'], clock=int(d['clock']), clock_in_question=int(d['qclk']), bucket=d['bk'],
               lost=int(d['bk'].startswith('lost')), gt=x['gt'])
    for k in ('a', 'b', 'c', 'd'):
        r = rr.get(k)
        row['margin_' + k] = None if r is None else r['margin']; row['correct_' + k] = None if r is None else r['correct']
    for k in ('storeA_orig', 'full_orig'):
        lg = REF[i].get(k); row['margin_' + k] = None if lg is None else round(margin(lg, x['gt']), 4); row['correct_' + k] = None if lg is None else int(int(np.argmax(lg)) == x['gt'])
    a = rr.get('a')
    if a: row.update(n_anchor=a['n_anchor'], n_anchor_tok=a['n_anchor_tok'], W=a['W'], n_vis_store=a['n_vis_store'], n_total=a['n_total'])
    for k in ('a', 'b', 'full'):
        r = rr.get(k)
        if r is not None and r.get('att') and not r['att'].get('fail'): row['attnear_' + k] = r['att']['near']; row['attvisnear_' + k] = r['att']['vis_near']; row['attcache_' + k] = r['att']['cache']
    if rr.get('full') is not None: row['margin_full_r46'] = rr['full']['margin']; row['correct_full_r46'] = rr['full']['correct']
    rows.append(row)
rng = np.random.default_rng(13)
def boot(pop, f, agg='mean'):
    """paired stat over questions, cluster bootstrap by video. f(row) -> value or None. agg mean or sum."""
    pairs = [(r['video'], f(r)) for r in pop if f(r) is not None]
    if not pairs: return None
    by = collections.defaultdict(list)
    for v, val in pairs: by[v].append(val)
    vs = list(by); arrs = [np.array(by[v], float) for v in vs]
    def stat(idx):
        s = np.concatenate([arrs[j] for j in idx]); return s.mean() if agg == 'mean' else s.sum()
    pt = stat(range(len(vs))); bs = np.array([stat(rng.integers(0, len(vs), len(vs))) for _ in range(NB)])
    return dict(n=len(pairs), nv=len(vs), est=float(pt), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
def fm(s, d=3): return 'NA' if s is None else ('%+.*f [%+.*f, %+.*f] (n=%d, %d videos)' % (d, s['est'], d, s['lo'], d, s['hi'], s['n'], s['nv']))
def md(k1, k2): return lambda r: None if r.get('margin_' + k1) is None or r.get('margin_' + k2) is None else r['margin_' + k1] - r['margin_' + k2]
def cd(k1, k2): return lambda r: None if r.get('correct_' + k1) is None or r.get('correct_' + k2) is None else r['correct_' + k1] - r['correct_' + k2]
CL = [r for r in rows if r['clock']]; NC = [r for r in rows if not r['clock']]
OUT = {}
P('\n## counts: clock %d (lost %d, other %d), non-clock %d' % (len(CL), sum(r['lost'] for r in CL), sum(1 - r['lost'] for r in CL), len(NC)))
P('\n## store and anchor sizes (reading a, per question)')
for k in ('n_anchor', 'n_anchor_tok', 'W', 'n_vis_store', 'n_total'):
    v = [r[k] for r in rows if k in r]; P('%-13s min %s median %s max %s' % (k, min(v), np.median(v), max(v)))
P('\n## accuracy and mean margin by reading')
for nm, pop in (('clock', CL), ('non-clock', NC), ('all', rows)):
    for k in ('a', 'b', 'c', 'd', 'storeA_orig', 'full_orig'):
        c = [r['correct_' + k] for r in pop if r.get('correct_' + k) is not None]; m = [r['margin_' + k] for r in pop if r.get('margin_' + k) is not None]
        P('%-9s %-12s n=%3d right %3d (%.1f%%) mean margin %+.3f' % (nm, k, len(c), sum(c), 100 * np.mean(c) if c else float('nan'), np.mean(m) if m else float('nan')))
P('\n## PRIMARY (88 clock questions): paired margin differences')
for k in ('b', 'c', 'd'):
    s = boot(CL, md('a', k)); OUT['m_a_' + k] = s; P('a - %s margin %s' % (k, fm(s)))
s = boot(CL, cd('a', 'b'), 'sum'); OUT['acc_a_b_clock'] = s; P('a - b right answers (questions) %s' % fm(s, 0))
for k in ('c', 'd'):
    s = boot(CL, cd('a', k), 'sum'); OUT['acc_a_' + k + '_clock'] = s; P('a - %s right answers (questions) %s' % (k, fm(s, 0)))
fl = collections.Counter((r['correct_a'], r['correct_b']) for r in CL if r['correct_a'] is not None and r['correct_b'] is not None)
P('clock flips a vs b: both right %d, only a %d, only b %d, neither %d' % (fl[(1, 1)], fl[(1, 0)], fl[(0, 1)], fl[(0, 0)]))
P('\n## kill rules')
k1 = OUT['m_a_b']['lo'] <= 0 or OUT['m_a_b']['est'] < 0.30
k2 = OUT['m_a_c'] is None or OUT['m_a_c']['lo'] <= 0
k3 = OUT['m_a_d'] is None or OUT['m_a_d']['lo'] <= 0
k4 = OUT['acc_a_b_clock']['est'] < 4
P('rule1 (a-b lower<=0 or est<0.30):', k1, '| rule2 (a-c lower<=0):', k2, '| rule3 (a-d lower<=0):', k3, '| rule4 (a-b < +4 q):', k4)
P('VERDICT:', 'KILLED' if (k1 or k2 or k3 or k4) else 'KEPT')
P('\n## guardrail (217 non-clock)')
s = boot(NC, md('a', 'b')); OUT['g_m'] = s; P('a - b margin %s' % fm(s))
s = boot(NC, cd('a', 'b'), 'sum'); OUT['g_acc'] = s; P('a - b right answers %s' % fm(s, 0))
P('guardrail tripped:', OUT['g_m']['lo'] < -0.15 or OUT['g_acc']['est'] < -5)
for k in ('c', 'd'):
    P('non-clock a - %s margin %s' % (k, fm(boot(NC, md('a', k)))))
P('\n## secondary: lost-bucket clock (25) vs other clock (63)')
for nm, pop in (('lost', [r for r in CL if r['lost']]), ('other', [r for r in CL if not r['lost']])):
    for k in ('b', 'c', 'd'):
        s = boot(pop, md('a', k)); OUT['sec_%s_m_a_%s' % (nm, k)] = s; P('%-5s a - %s margin %s' % (nm, k, fm(s)))
    s = boot(pop, cd('a', 'b'), 'sum'); OUT['sec_%s_acc' % nm] = s; P('%-5s a - b right answers %s' % (nm, fm(s, 0)))
P('\n## reference only (not used for the verdict)')
for nm, pop in (('clock', CL), ('non-clock', NC)):
    P('%-9s full_orig - storeA_orig margin %s' % (nm, fm(boot(pop, md('full_orig', 'storeA_orig')))))
    P('%-9s b - storeA_orig margin %s' % (nm, fm(boot(pop, md('b', 'storeA_orig')))))
    P('%-9s a - storeA_orig margin %s' % (nm, fm(boot(pop, md('a', 'storeA_orig')))))
    P('%-9s a - storeA_orig right answers %s' % (nm, fm(boot(pop, cd('a', 'storeA_orig'), 'sum'), 0)))
    P('%-9s full_orig - a margin %s' % (nm, fm(boot(pop, md('full_orig', 'a')))))
P('\n## representation: attention of question clock tokens to entries within the stated time +-15 s (questions stating a clock time)')
QC = [r for r in rows if r['clock_in_question']]
for k in ('a', 'b', 'full'):
    v = [r['attnear_' + k] for r in QC if 'attnear_' + k in r]; vv = [r['attvisnear_' + k] for r in QC if 'attvisnear_' + k in r]; vc = [r['attcache_' + k] for r in QC if 'attcache_' + k in r]
    if v: P('%-4s n=%d share near (all entries) mean %.5f median %.5f | visual near mean %.5f | cache total mean %.3f' % (k, len(v), np.mean(v), np.median(v), np.mean(vv), np.mean(vc)))
s = boot(QC, lambda r: r['attnear_a'] - r['attnear_b'] if 'attnear_a' in r and 'attnear_b' in r else None); OUT['att_a_b'] = s; P('near share a - b %s' % fm(s, 5))
s = boot(QC, lambda r: r['attvisnear_a'] - r['attvisnear_b'] if 'attvisnear_a' in r and 'attvisnear_b' in r else None); OUT['attvis_a_b'] = s; P('visual-near share a - b %s' % fm(s, 5))
FQ = [r for r in QC if 'attnear_full' in r]
if FQ:
    for k in ('a', 'b'):
        P('on the %d full-KV questions: near share %s %.5f vs full %.5f; visual near %s %.5f vs full %.5f' % (len(FQ), k, np.mean([r['attnear_' + k] for r in FQ]), np.mean([r['attnear_full'] for r in FQ]),
          k, np.mean([r['attvisnear_' + k] for r in FQ]), np.mean([r['attvisnear_full'] for r in FQ])))
    P('full KV (this run) margin mean %.3f right %d/%d' % (np.mean([r['margin_full_r46'] for r in FQ]), sum(r['correct_full_r46'] for r in FQ), len(FQ)))
P('\n## videos')
st = [r for r in VR if r['cond'] == 'store']
P('store videos %d, chunks %d, stream sec %.0f (%.4f s/chunk), final anchors median %s, final anchor tok median %s, non-text per chunk %.2f' % (
    len(st), sum(r['chunks'] for r in st), sum(r['sec_stream'] for r in st), sum(r['sec_stream'] for r in st) / max(1, sum(r['chunks'] for r in st)),
    np.median([r['final_n_anchor'] for r in st]) if st else None, np.median([r['final_n_anchor_tok'] for r in st]) if st else None, np.mean([r['nontext_per_chunk'] for r in st]) if st else 0))
fu = [r for r in VR if r['cond'] == 'full']; P('full videos %d stream sec %.0f' % (len(fu), sum(r['sec_stream'] for r in fu)))
import csv
keys = ['id', 'video', 'task', 'bucket', 'lost', 'clock', 'clock_in_question', 'gt'] + [p + k for k in ('a', 'b', 'c', 'd') for p in ('margin_', 'correct_')] + \
       ['margin_storeA_orig', 'correct_storeA_orig', 'margin_full_orig', 'correct_full_orig', 'n_anchor', 'n_anchor_tok', 'W', 'n_vis_store', 'n_total',
        'attnear_a', 'attnear_b', 'attnear_full', 'attvisnear_a', 'attvisnear_b', 'attvisnear_full', 'margin_full_r46', 'correct_full_r46']
with open(RD + '/perq_r46.csv', 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); wtr.writeheader()
    for r in sorted(rows, key=lambda r: (r['video'], r['id'])): wtr.writerow(r)
FIG = {}
for nm, pop in (('clock', CL), ('non-clock', NC), ('clock lost', [r for r in CL if r['lost']]), ('clock other', [r for r in CL if not r['lost']])):
    FIG[nm] = {k: boot(pop, md('a', k)) for k in ('b', 'c', 'd')}
json.dump(dict(OUT=OUT, FIG=FIG), open(RD + '/fig_r46.json', 'w'))
P('done')
