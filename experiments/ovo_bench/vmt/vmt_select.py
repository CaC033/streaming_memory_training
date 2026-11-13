"""ovo-111 data: questions on the videos we actually have, split and selection.
Questions = data/vmt/qa_time.json on videos with a transcode (ActivityNet / YouCook2: data/vmt/v2/<stem>.mp4; Vript: data/vript/v2/<yid>.mp4).
Multiple choice only (lead 2026-11-13: open answers are no longer unique once the time is removed). No question is dropped for its wording: a stem
ending in from/between/during/at/to + '?' after the time removal loses that preposition (in/of/on/with kept as they read naturally). Dropped: evidence
starting at or after the video end (the end is clipped to the video length). Tag whole = 'questions about the whole clip', regex WHOLE below. nC = frames // 2 of the 2-fps transcode.
Split by video 9:1 (seed 111) for ActivityNet and YouCook2; the 77 Vript videos keep the ovo-106 split (qa77.json).
Selection for WeMM encoding: target videos (nC <= 1500 s, >= 3 multiple-choice questions) 300 train / 60 val; filler pools 400 train / 120 val (other
videos of the same split, any length). Outputs data/vmt/qa_final.json, data/vmt/split.json, data/vmt/sel.json."""
import json, os, re, random, collections
from decord import VideoReader, cpu
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data'
Q = json.load(open(f'{D}/vmt/qa_time.json')); S77 = {x['vid']: x['split'] for x in json.load(open(f'{D}/vmarathon/qa77.json'))}
def path_of(x):
    stem = os.path.basename(x['video'])[:-4] if x['source'] != 'Panda-70M' else x['yid']
    p = f'{D}/vript/v2/{stem}.mp4' if x['source'] == 'Panda-70M' else f'{D}/vmt/v2/{stem}.mp4'
    return stem, p
WHOLE = re.compile(r'\b(main|primary)\s+(activity|action|event|focus)\b|\bfocus|emphasi|occurs first|\bsequence', re.I)
NC = {}; drop = collections.Counter(); keep_prep = collections.Counter(); out = []
for x in Q:
    if x['fmt'] != 'mc': drop['open_answer'] += 1; continue
    stem, p = path_of(x)
    if stem not in NC: NC[stem] = (len(VideoReader(p, ctx=cpu(0))) // 2) if os.path.exists(p) else None
    if NC[stem] is None: drop['no_video'] += 1; continue
    m = re.search(r'\b(from|between|during|at|to|in|of|on|with)\?$', x['question'])
    if m and m.group(1) in ('from', 'between', 'during', 'at', 'to'): x = dict(x, question=x['question'][:m.start()].rstrip() + '?'); keep_prep['stripped_' + m.group(1)] += 1
    elif m: keep_prep['kept_' + m.group(1)] += 1
    a, b = x['ev']
    if a >= NC[stem]: drop['evidence_after_end'] += 1; continue
    out.append(dict(x, stem=stem, path=p, nC=NC[stem], ev=[a, min(b, NC[stem])], whole=int(bool(WHOLE.search(x['question'])))))
vids = sorted({(x['source'], x['stem']) for x in out}); rng = random.Random(111); split = {}
for src in ('ActivityNet', 'YouCook2'):
    vv = [s for so, s in vids if so == src]; rng.shuffle(vv); nval = round(len(vv) / 10)
    for i, s in enumerate(vv): split[s] = 'val' if i < nval else 'train'
for so, s in vids:
    if so == 'Panda-70M': split[s] = S77[s]
for x in out: x['split'] = split[x['stem']]
json.dump(out, open(f'{D}/vmt/qa_final.json', 'w')); json.dump(split, open(f'{D}/vmt/split.json', 'w'))
C = collections.defaultdict(collections.Counter)
for x in out: C[(x['source'], x['split'])]['q'] += 1; C[(x['source'], x['split'])]['whole'] += x['whole']
nv = collections.Counter((so, split[s]) for so, s in vids)
print('USABLE', json.dumps({f'{a}/{b}': dict(mc=C[(a, b)]['q'], whole_clip=C[(a, b)]['whole'], videos=nv[(a, b)]) for a, b in sorted(C)}))
print('DROPPED', dict(drop), 'ENDING_PREP', dict(keep_prep)); print('WHOLE_EXAMPLES', [x['question'] for x in out if x['whole']][:8])
nmc = collections.Counter(x['stem'] for x in out if x['fmt'] == 'mc'); info = {s: (so, NC[s]) for so, s in vids}; P = {x['stem']: x['path'] for x in out}
sel = []
for spl, nt, nf in (('train', 300, 400), ('val', 60, 120)):
    vv = sorted(s for s in info if split[s] == spl); r2 = random.Random(1110 + (spl == 'val'))
    tg = [s for s in vv if info[s][1] <= 1500 and nmc[s] >= 3]; r2.shuffle(tg); tg = sorted(tg[:nt])
    rest = [s for s in vv if s not in set(tg)]; r2.shuffle(rest); fl = sorted(rest[:nf])
    sel += [dict(stem=s, path=P[s], split=spl, role='target', source=info[s][0], nC=info[s][1], n_mc=nmc[s]) for s in tg] + [dict(stem=s, path=P[s], split=spl, role='filler', source=info[s][0], nC=info[s][1], n_mc=nmc[s]) for s in fl]
    print('SEL', spl, 'targets', len(tg), 'of eligible', len([s for s in vv if info[s][1] <= 1500 and nmc[s] >= 3]), 'fillers', len(fl), 'target seconds', sum(info[s][1] for s in tg), 'filler seconds', sum(info[s][1] for s in fl))
json.dump(sel, open(f'{D}/vmt/sel.json', 'w')); print('SEL_TOTAL videos', len(sel), 'seconds', sum(x['nC'] for x in sel))
