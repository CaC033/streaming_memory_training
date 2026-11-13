"""ovo-111 data: VideoMarathon questions with an evidence time range in the question stem (part before '\nOptions:').
Keep: sources ActivityNet, YouCook2, and Panda-70M only for the 77 Vript videos we have; exactly one MM:SS-MM:SS (or H:MM:SS) range in the stem; no
time in any option; question type without 'temporal-gap' or 'localization'. The phrase carrying the range is removed (in/during/between/from/within/
at/over/throughout [the] [video] [clip/segment/...] RANGE [clip/segment/...], also 'in the RANGE clip' and a bare '(RANGE)'); questions with any
time left, or with fewer than 4 words after removal, are dropped. The range is kept only as evidence time (seconds). Output data/vmt/qa_time.json."""
import pandas as pd, json, re, collections, random, os
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
d = pd.read_parquet(f'{D}/vmarathon/data/train-00000-of-00001.parquet', columns=['video', 'data_source', 'answer', 'question_type', 'id', 'question', 'URL'])
V77 = {x['vid'] for x in json.load(open(f'{D}/vmarathon/qa77.json'))}
yid = d.URL.str.extract(r'v=([A-Za-z0-9_-]{11})')[0]
keep = d.data_source.isin(['ActivityNet', 'YouCook2']) | ((d.data_source == 'Panda-70M') & yid.isin(V77))
d = d[keep].assign(yid=yid[keep]); print('rows in sources', len(d), d.data_source.value_counts().to_dict(), flush=True)
T = r'\d{1,2}:\d{2}(?::\d{2})?'; RANGE = rf'(?P<a>{T})\s*(?:-|–|—|~|to)\s*(?P<b>{T})'; ANYT = re.compile(r'\d{1,2}:\d{2}')
NOUN = r'(?:clip|segment|portion|part|section|interval|period|timeframe|time\s*frame|time\s*span|span|window|scene|moment|timestamp|range)'
PH = [re.compile(rf'[\s,]*\b(?:in|during|between|from|within|at|over|throughout|for)\s+(?:the\s+)?(?:video\s+)?{NOUN}\s*(?:of\s+the\s+video\s+)?(?:from\s+|between\s+)?\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),   # in the clip (from) RANGE
      re.compile(rf'[\s,]*\b(?:in|during|within|at|over|throughout|for)\s+(?:the\s+)?\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),   # in the RANGE clip / during RANGE
      re.compile(rf'[\s,]*\b(?:from|between)\s+\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),   # from RANGE (a preposition before it stays: 'engaged in from X to Y' -> 'engaged in')
      re.compile(rf'[\s,]*\(\s*{RANGE}\s*\)', re.I), re.compile(rf'[\s,]*\b{NOUN}\s+\(?{RANGE}\)?', re.I)]
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
OPT = re.compile(r'^([A-Z])\.\s*(.*)$'); bad = collections.Counter(); out = []; samples = []
for r in d.itertuples():
    if 'temporal-gap' in r.question_type or 'localization' in r.question_type: bad['type'] += 1; continue
    fmt = r.question_type.rsplit('/', 1)[-1]
    stem, _, rest = r.question.partition('\nOptions:') if fmt == 'mc' else (r.question, '', '')
    rg = list(re.finditer(RANGE, stem))
    if len(rg) != 1: bad['ranges_%d' % min(len(rg), 2)] += 1; continue
    a, b = sec(rg[0].group('a')), sec(rg[0].group('b'))
    if b <= a: bad['range_order'] += 1; continue
    opts = []
    if fmt == 'mc':
        lines = [l.strip() for l in rest.strip().split('\n') if l.strip()]
        for l in lines:
            m = OPT.match(l)
            if m: opts.append(m.group(2).strip())
        letters = [chr(65 + i) for i in range(len(opts))]; m = OPT.match(r.answer.strip())
        if not opts or not m or m.group(1) not in letters: bad['mc_parse'] += 1; continue
        if any(ANYT.search(o) for o in opts): bad['time_in_option'] += 1; continue
        gt = letters.index(m.group(1))
    q = stem
    for p in PH:
        q2 = p.sub(' ', q, count=1)
        if q2 != q: q = q2; break
    q = re.sub(r'\s+', ' ', q).strip(); q = re.sub(r'\s+([,?.!;:])', r'\1', q); q = re.sub(r'^[,;:]\s*', '', q); q = re.sub(r',\s*([?.!])', r'\1', q)
    if ANYT.search(q): bad['time_left'] += 1; continue
    if len(q.split()) < 4: bad['too_short'] += 1; continue
    if q and q[0].islower(): q = q[0].upper() + q[1:]
    sep = re.search(r'(-|–|—|~|to)', stem[rg[0].start('a') + len(rg[0].group('a')):rg[0].start('b')]).group(1)
    x = dict(id=r.id, source=r.data_source, video=r.video, yid=r.yid, type=r.question_type, fmt=fmt, question=q, ev=[a, b], stem_orig=stem.strip(), sep=sep, two_digit=bool(re.fullmatch(r'\d{2}:\d{2}', rg[0].group('a')) and re.fullmatch(r'\d{2}:\d{2}', rg[0].group('b'))))
    if fmt == 'mc': x.update(options=opts, gt=gt)
    else: x['answer'] = r.answer.strip()
    out.append(x)
os.makedirs(f'{D}/vmt', exist_ok=True); json.dump(out, open(f'{D}/vmt/qa_time.json', 'w'))
C = collections.defaultdict(lambda: collections.Counter())
for x in out: C[x['source']]['q'] += 1; C[x['source']]['mc'] += x['fmt'] == 'mc'
nv = {s: len({x['yid'] for x in out if x['source'] == s}) for s in C}
print('KEPT', json.dumps({s: dict(questions=C[s]['q'], mc=C[s]['mc'], videos=nv[s]) for s in C}), flush=True); print('DROPPED', dict(bad), flush=True)
for s_ in C: print('BY_RANGE_STYLE', s_, dict(collections.Counter((x['sep'], x['two_digit'], x['fmt']) for x in out if x['source'] == s_)))
ok_h = [x for x in out if x['sep'] == '-' and x['two_digit']]; print('ONLY_MMSS_HYPHEN', {s_: dict(questions=sum(x['source'] == s_ for x in ok_h), mc=sum(x['source'] == s_ and x['fmt'] == 'mc' for x in ok_h), videos=len({x['yid'] for x in ok_h if x['source'] == s_})) for s_ in C})
print('ENDS_WITH_PREP', sum(bool(re.search(r'\b(in|from|during|at|of|between)\?$', x['question'])) for x in out), [x['question'] for x in out if re.search(r'\b(in|from|during|at|of|between)\?$', x['question'])][:5])
random.seed(0)
for x in random.sample(out, 25): print('SAMPLE |', x['stem_orig'][:160].replace('\n', ' '), '||', x['question'][:160])
glued = [x for x in out if re.search(r'[a-z](clip|segment)\b', x['question'])]
print('GLUED_WORD_CHECK', len(glued), [x['question'][:100] for x in glued[:5]])
