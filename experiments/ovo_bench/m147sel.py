"""ovo-147 questions for the newly downloaded ActivityNet / YouCook2 videos. Rule = vmt/vmt_select.py per question, unchanged (MC only; a trailing
from/between/during/at/to before '?' is stripped, in/of/on/with kept; drop evidence starting at or after the video end, clip the end; whole tag
regex WHOLE; nC = frames // 2 of the 2-fps transcode). Only stems that have a data/vmt/v2 transcode and are NOT in data/vmt/qa_final.json.
All new videos get split 'train' (the validation streams stay unchanged). Outputs results/r147/data/qa147.json (qa_final format) and
results/r147/data/sel147.json (every new video with >= 1 kept MC question; role 'target' as in sel133)."""
import json, os, re, collections
from decord import VideoReader, cpu
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/data'
Q = json.load(open(f'{D}/vmt/qa_time.json')); OLD = {x['stem'] for x in json.load(open(f'{D}/vmt/qa_final.json'))}
SPL = json.load(open(f'{D}/vmt/split.json'))
WHOLE = re.compile(r'\b(main|primary)\s+(activity|action|event|focus)\b|\bfocus|emphasi|occurs first|\bsequence', re.I)
NC = {}; drop = collections.Counter(); keep_prep = collections.Counter(); out = []
for x in Q:
    if x['source'] not in ('ActivityNet', 'YouCook2'): continue
    stem = os.path.basename(x['video'])[:-4]; p = f'{D}/vmt/v2/{stem}.mp4'
    if stem in OLD or stem in SPL: continue
    if x['fmt'] != 'mc': drop['open_answer'] += 1; continue
    if stem not in NC: NC[stem] = (len(VideoReader(p, ctx=cpu(0))) // 2) if os.path.exists(p) else None
    if NC[stem] is None: drop['no_video'] += 1; continue
    m = re.search(r'\b(from|between|during|at|to|in|of|on|with)\?$', x['question'])
    if m and m.group(1) in ('from', 'between', 'during', 'at', 'to'): x = dict(x, question=x['question'][:m.start()].rstrip() + '?'); keep_prep['stripped_' + m.group(1)] += 1
    elif m: keep_prep['kept_' + m.group(1)] += 1
    a, b = x['ev']
    if a >= NC[stem]: drop['evidence_after_end'] += 1; continue
    out.append(dict(x, stem=stem, path=p, nC=NC[stem], ev=[a, min(b, NC[stem])], whole=int(bool(WHOLE.search(x['question']))), split='train'))
json.dump(out, open(f'{B}/results/r147/data/qa147.json', 'w'))
nmc = collections.Counter(x['stem'] for x in out); info = {x['stem']: (x['source'], x['nC'], x['path']) for x in out}
sel = [dict(stem=s, path=info[s][2], split='train', role='target', source=info[s][0], nC=info[s][1], n_mc=nmc[s]) for s in sorted(info)]
json.dump(sel, open(f'{B}/results/r147/data/sel147.json', 'w'))
el = [s for s in info if info[s][1] <= 1500 and nmc[s] >= 3]
print('SEL147', json.dumps(dict(videos_with_transcode=sum(v is not None for v in NC.values()), videos_no_video=sum(v is None for v in NC.values()), mc_kept=len(out),
      by_source=dict(collections.Counter(x['source'] for x in out)), sel_videos=len(sel), stream_targets=len(el), mc_on_targets=sum(nmc[s] for s in el),
      seconds=sum(info[s][1] for s in info), dropped=dict(drop), prep=dict(keep_prep))), flush=True)
