"""ovo-143 questions: VideoMarathon Panda-70M multiple-choice questions on the downloaded long videos of data/panda300 (done.log 'ok').
Rules copied unchanged from vmt/vmt_build.py (exactly one MM:SS-MM:SS / H:MM:SS range in the stem; no time in any option; type without 'temporal-gap'
or 'localization'; the phrase carrying the range is removed by the same regex list; any time left or < 4 words -> dropped) and vmt/vmt_select.py
(trailing from/between/during/at/to + '?' loses the preposition; whole-clip tag WHOLE). The evidence-after-end rule and the clip of the evidence end to
the video length need nC and are applied by the encoder / probe (m143w.py writes nC). Output data/panda300/qa143.json (same fields as qa_final.json
except path / nC / split)."""
import pandas as pd, json, re, collections, os
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
OK = {l.split()[0] for l in open(f'{D}/panda300/done.log') if len(l.split()) == 2 and l.split()[1] == 'ok'}
d = pd.read_parquet(f'{D}/vmarathon/data/train-00000-of-00001.parquet', columns=['video', 'data_source', 'answer', 'question_type', 'id', 'question', 'URL'])
d = d[d.data_source == 'Panda-70M']; yid = d.video.str.extract(r'^panda/(.+)\.mp4$')[0]; d = d.assign(yid=yid)
cnt0 = collections.Counter(); cnt0['panda_rows'] = len(d); d = d[d.yid.isin(OK)]; cnt0['rows_on_ok_videos'] = len(d); cnt0['mc_rows_on_ok_videos'] = int(d.question_type.str.endswith('/mc').sum())
print('ROWS', dict(cnt0), 'ok videos', len(OK), flush=True)
T = r'\d{1,2}:\d{2}(?::\d{2})?'; RANGE = rf'(?P<a>{T})\s*(?:-|–|—|~|to)\s*(?P<b>{T})'; ANYT = re.compile(r'\d{1,2}:\d{2}')
NOUN = r'(?:clip|segment|portion|part|section|interval|period|timeframe|time\s*frame|time\s*span|span|window|scene|moment|timestamp|range)'
PH = [re.compile(rf'[\s,]*\b(?:in|during|between|from|within|at|over|throughout|for)\s+(?:the\s+)?(?:video\s+)?{NOUN}\s*(?:of\s+the\s+video\s+)?(?:from\s+|between\s+)?\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),
      re.compile(rf'[\s,]*\b(?:in|during|within|at|over|throughout|for)\s+(?:the\s+)?\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),
      re.compile(rf'[\s,]*\b(?:from|between)\s+\(?{RANGE}\)?(?:\s+(?:{NOUN}|of\s+the\s+video|mark))?', re.I),
      re.compile(rf'[\s,]*\(\s*{RANGE}\s*\)', re.I), re.compile(rf'[\s,]*\b{NOUN}\s+\(?{RANGE}\)?', re.I)]
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
WHOLE = re.compile(r'\b(main|primary)\s+(activity|action|event|focus)\b|\bfocus|emphasi|occurs first|\bsequence', re.I)
OPT = re.compile(r'^([A-Z])\.\s*(.*)$'); bad = collections.Counter(); keep_prep = collections.Counter(); out = []
for r in d.itertuples():
    fmt = r.question_type.rsplit('/', 1)[-1]
    if fmt != 'mc': bad['open_answer'] += 1; continue
    if 'temporal-gap' in r.question_type or 'localization' in r.question_type: bad['type'] += 1; continue
    stem, _, rest = r.question.partition('\nOptions:')
    rg = list(re.finditer(RANGE, stem))
    if len(rg) != 1: bad['ranges_%d' % min(len(rg), 2)] += 1; continue
    a, b = sec(rg[0].group('a')), sec(rg[0].group('b'))
    if b <= a: bad['range_order'] += 1; continue
    opts = []; lines = [l.strip() for l in rest.strip().split('\n') if l.strip()]
    for l in lines:
        m = OPT.match(l)
        if m: opts.append(m.group(2).strip())
    letters = [chr(65 + i) for i in range(len(opts))]; m = OPT.match(r.answer.strip())
    if not opts or not m or m.group(1) not in letters: bad['mc_parse'] += 1; continue
    if any(ANYT.search(o) for o in opts): bad['time_in_option'] += 1; continue
    gt = letters.index(m.group(1)); q = stem
    for p in PH:
        q2 = p.sub(' ', q, count=1)
        if q2 != q: q = q2; break
    q = re.sub(r'\s+', ' ', q).strip(); q = re.sub(r'\s+([,?.!;:])', r'\1', q); q = re.sub(r'^[,;:]\s*', '', q); q = re.sub(r',\s*([?.!])', r'\1', q)
    if ANYT.search(q): bad['time_left'] += 1; continue
    if len(q.split()) < 4: bad['too_short'] += 1; continue
    if q and q[0].islower(): q = q[0].upper() + q[1:]
    sep = re.search(r'(-|–|—|~|to)', stem[rg[0].start('a') + len(rg[0].group('a')):rg[0].start('b')]).group(1)
    m2 = re.search(r'\b(from|between|during|at|to|in|of|on|with)\?$', q)
    if m2 and m2.group(1) in ('from', 'between', 'during', 'at', 'to'): q = q[:m2.start()].rstrip() + '?'; keep_prep['stripped_' + m2.group(1)] += 1
    elif m2: keep_prep['kept_' + m2.group(1)] += 1
    out.append(dict(id=r.id, source='Panda-70M', video=r.video, yid=r.yid, type=r.question_type, fmt='mc', question=q, ev=[a, b], stem_orig=stem.strip(), sep=sep,
                    two_digit=bool(re.fullmatch(r'\d{2}:\d{2}', rg[0].group('a')) and re.fullmatch(r'\d{2}:\d{2}', rg[0].group('b'))), options=opts, gt=gt, stem=r.yid,
                    whole=int(bool(WHOLE.search(q)))))
json.dump(out, open(f'{D}/panda300/qa143.json', 'w'))
print('KEPT', len(out), 'videos', len({x['yid'] for x in out}), 'whole', sum(x['whole'] for x in out), 'DROPPED', dict(bad), 'PREP', dict(keep_prep), flush=True)
print('NOPT', dict(collections.Counter(len(x['options']) for x in out)), 'GT', dict(collections.Counter(x['gt'] for x in out)), 'TYPES', dict(collections.Counter(x['type'] for x in out).most_common(12)), flush=True)
import random; random.seed(0)
for x in random.sample(out, 12): print('SAMPLE |', x['stem_orig'][:170].replace('\n', ' '), '||', x['question'][:170], '|| ev', x['ev'], flush=True)
print('Q_DONE', flush=True)
