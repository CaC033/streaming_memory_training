"""ovo-48 input builder (CPU). Text-only readings of the ovo-18 saved record (results/lvb_s18/rec/<video>.json) for every LVBench question.
Asked moment: times written in the question (mm:ss, mmm:ss or h:mm:ss); if >=2 options carry times (answer is a time), every option's
time span is added (so the deleted / replaced lines do not point to the correct option). Questions without a written time: the annotated
evidence span (ev_a, ev_b) -- diagnostic only. Covering lines = record lines whose 'From A to B' span overlaps an asked span (inclusive);
if none overlaps, the nearest line.
Readings (text before the question, lvb_captext format):
  full         whole record
  del_line     covering lines removed
  del_rand     same number of random non-covering lines removed (control)
  notime_line  covering lines with every written time removed (line head and in-text), content kept
  notime_all   every line with every written time removed
  other        record of the donor video used by ovo-18 'other' (src_video); only where ovo-18 had one
  q_only       no record
  exp_events   covering lines replaced by all pre-merge events inside their span, each 'From mm:ss to mm:ss: text'
  exp_wrong    whole record + as many consecutive pre-merge events as the covering lines hold, taken from outside the covering
               lines, inserted at their own place (length-matched control: same amount of own-video detail, wrong moment)
  exp_near     covering lines replaced by the pre-merge events that overlap the asked spans +-30 s only
Output: results/t48/inputs.jsonl (one row per question with all texts) and results/t48/inputs_summary.txt."""
import json, re, glob, random, collections, os, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
os.chdir(B)
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
CLK_NARROW = r"\b\d{1,2}:\d{2}(:\d{2})?\b"            # r47_analyze.py
TIME = r"\d{1,3}:\d{2}(?::\d{2})?"
CLK_WIDE = r"\b" + TIME + r"\b"
def is_clock(x, pat): return bool(re.search(pat, x['question'])) or sum(bool(re.search(pat, o)) for o in x['options']) >= 2
def tsec(s):
    p = [int(v) for v in s.split(':')]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]
def times(s): return [tsec(m.group(0)) for m in re.finditer(CLK_WIDE, s)]
HEADRE = re.compile(r'^From (\d+):(\d{2}) to (\d+):(\d{2}):')
STRIP = re.compile(r"\(?\b(?:(?:[Ff]rom|[Aa]t|[Bb]y|[Uu]ntil|[Tt]ill|[Aa]round|[Bb]etween|[Aa]fter|[Bb]efore|[Ss]ince|[Ss]tarting at|[Bb]eginning at)\s+(?:about\s+|around\s+)?)?"
                   + TIME + r"(?:\s*(?:–|—|-|to|and|until)\s*" + TIME + r")?\)?\s*[,:;]?\s*")
def strip_times(l):
    s = STRIP.sub(' ', l); s = re.sub(r'\s{2,}', ' ', s).strip(); s = re.sub(r'^[,:;\s]+', '', s); s = re.sub(r'\s+([.,;:)])', r'\1', s); s = re.sub(r'\(\s*\)', '', s)
    return s
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def ev_line(e): return f"From {mmss(e[0])} to {mmss(e[1])}: {' '.join(e[2].split())}"
REC = {}
for f in glob.glob('results/lvb_s18/rec/*.json'):
    d = json.load(open(f)); L = d['record'].split('\n'); sp = []
    for l in L:
        m = HEADRE.match(l); sp.append((int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])))
    REC[d['video']] = dict(lines=L, spans=sp, events=d['events'])
DON = {}
for f in glob.glob('results/lvb_s18/kf_p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q' and r['reading'] == 'other': DON[r['id']] = r['src_video']
def asked(x):
    qt = times(x['question']); ot = [times(o) for o in x['options']]
    ans_time = sum(bool(t) for t in ot) >= 2
    S = []
    if qt: S.append((min(qt), max(qt)))
    if ans_time: S += [(min(t), max(t)) for t in ot if t]
    src = 'question' if qt else ('options' if ans_time else 'evidence')
    if not S and x.get('ev_a') is not None:
        a, b = sorted([float(x['ev_a']), float(x['ev_b'])]); S = [(a, b)]
    return S, src, ans_time, bool(qt)
def cover(spans, S):
    idx = sorted({j for j, (a, b) in enumerate(spans) for (s, e) in S if a <= e and b >= s})
    if not idx and S:
        idx = sorted({min(range(len(spans)), key=lambda j: min(abs(spans[j][0] - s), abs(spans[j][1] - s), abs(spans[j][0] - e), abs(spans[j][1] - e))) for s, e in S})
    return idx
rows = []; stat = collections.Counter()
for x in Q:
    v = x['video_rel']; Rv = REC[v]; L, sp, E = Rv['lines'], Rv['spans'], Rv['events']
    S, src, ans_time, qtime = asked(x); cov = cover(sp, S)
    rng = random.Random(48000 + x['id'])
    non = [j for j in range(len(L)) if j not in cov]; rnd = sorted(rng.sample(non, min(len(cov), len(non))))
    def evs_in(j): a, b = sp[j]; return [ev_line(e) for e in E if a <= (e[0] + e[1]) / 2 <= b] or [L[j]]
    nev = [len(evs_in(j)) for j in range(len(L))]; ncov = sum(nev[j] for j in cov)
    # length-matched control: as many consecutive pre-merge events as the covering lines hold, taken from outside the covering
    # lines (true times kept), inserted after the record line that contains them; the record itself is kept whole
    cspan = [sp[j] for j in cov]; out_ev = [e for e in E if not any(a <= (e[0] + e[1]) / 2 <= b for a, b in cspan)]
    if len(out_ev) > ncov: st0 = rng.randrange(0, len(out_ev) - ncov + 1); win = out_ev[st0:st0 + ncov]
    else: win = out_ev
    T = {}
    T['full'] = '\n'.join(L)
    T['del_line'] = '\n'.join(l for j, l in enumerate(L) if j not in cov)
    T['del_rand'] = '\n'.join(l for j, l in enumerate(L) if j not in rnd)
    T['notime_line'] = '\n'.join(strip_times(l) if j in cov else l for j, l in enumerate(L))
    T['notime_all'] = '\n'.join(strip_times(l) for l in L)
    if x['id'] in DON: T['other'] = '\n'.join(REC[DON[x['id']]]['lines'])
    T['q_only'] = None
    T['exp_events'] = '\n'.join('\n'.join(evs_in(j)) if j in cov else l for j, l in enumerate(L))
    wl = []
    for j, l in enumerate(L):
        a, b = sp[j]; wl.append(l); wl += [ev_line(e) for e in win if a <= (e[0] + e[1]) / 2 <= b and (j == len(L) - 1 or (e[0] + e[1]) / 2 < b)]
    T['exp_wrong'] = '\n'.join(wl)
    near = [ev_line(e) for e in E if any(e[0] <= e_ + 30 and e[1] >= s_ - 30 for s_, e_ in S)]
    out = []; done_near = False
    for j, l in enumerate(L):
        if j in cov:
            if not done_near: out += near or [l]; done_near = True
        else: out.append(l)
    T['exp_near'] = '\n'.join(out)
    rows.append(dict(id=x['id'], video=v, task=x['task'], gt=x['gt'], clock_narrow=is_clock(x, CLK_NARROW), clock_wide=is_clock(x, CLK_WIDE),
                     asked=S, asked_src=src, ans_time=ans_time, qtime=qtime, cover=cov, cover_span_s=[sp[j][1] - sp[j][0] for j in cov], rand=rnd, cover_nev=[nev[j] for j in cov], n_wrong_ev=len(win),
                     n_lines=len(L), n_near=len(near), donor=DON.get(x['id']), texts=T))
    stat[src] += 1
os.makedirs('results/t48', exist_ok=True)
with open('results/t48/inputs.jsonl', 'w') as fo:
    for r in rows: fo.write(json.dumps(r) + '\n')
import statistics as st
o = []
def P(*a): o.append(' '.join(str(z) for z in a)); print(o[-1])
P('questions', len(rows), '| clock narrow', sum(r['clock_narrow'] for r in rows), '| clock wide', sum(r['clock_wide'] for r in rows), '| asked source', dict(stat))
P('clock wide: answer is time', sum(r['ans_time'] for r in rows if r['clock_wide']), '| question has time', sum(r['qtime'] for r in rows if r['clock_wide']))
P('wide-only clock ids', [r['id'] for r in rows if r['clock_wide'] and not r['clock_narrow']], '| narrow-only', [r['id'] for r in rows if r['clock_narrow'] and not r['clock_wide']])
for grp, pop in [('clock wide', [r for r in rows if r['clock_wide']]), ('non-clock', [r for r in rows if not r['clock_wide']])]:
    P(grp, 'covering lines per q median', st.median(len(r['cover']) for r in pop), 'max', max(len(r['cover']) for r in pop),
      '| covering span s median', st.median(s for r in pop for s in r['cover_span_s']), '| near events median', st.median(r['n_near'] for r in pop),
      '| other available', sum('other' in r['texts'] for r in pop))
# residual times after stripping
vs = {}
for r in rows: vs.setdefault(r['video'], r)
P('residual mm:ss in notime_all over 103 records', sum(len(re.findall(CLK_WIDE, r['texts']['notime_all'])) for r in vs.values()),
  '| mm:ss in full', sum(len(re.findall(CLK_WIDE, r['texts']['full'])) for r in vs.values()))
ex = rows[[i for i, r in enumerate(rows) if r['clock_wide']][0]]
P('example id', ex['id'], 'asked', ex['asked'], 'cover', ex['cover'])
P('full cover line:', repr(ex['texts']['full'].split('\n')[ex['cover'][0]][:400]))
P('stripped     :', repr(strip_times(ex['texts']['full'].split('\n')[ex['cover'][0]])[:400]))
open('results/t48/inputs_summary.txt', 'w').write('\n'.join(o) + '\n')
