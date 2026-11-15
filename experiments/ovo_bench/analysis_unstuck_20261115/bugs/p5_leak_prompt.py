
import json, os, random, numpy as np, collections, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results'
S = json.load(open(f'{B}/data/vript/streams.json')); VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); PK = json.load(open(f'{R}/r111/val_pick.json'))['targets']; BYV = {s['target']: s for s in VS}
base = lambda s: s[2:] if s.startswith('v_') else s
vsplit = {}
for o in S:
    for sg in o['segs']: vsplit.setdefault(sg['video'], set()).add(o['split'])
vstem_all = {pc['stem'] for s in VS for pc in s['pieces']}; hit = {s: [(x, sorted(vsplit[x])) for x in vsplit if base(s) in x] for s in vstem_all}; hit = {s: h for s, h in hit.items() if h}
print('E1. VideoMarathon validation-stream videos that are also Vript videos:', hit)
pk_stems = {pc['stem'] for t in PK for pc in BYV[t]['pieces']}; print('    of these, inside the 20 picked validation streams:', sorted(set(hit) & pk_stems))
nq = 0
for t in PK:
    for q in BYV[t]['qs']:
        if q['fmt'] == 'mc' and q.get('stem', t) in hit: nq += 1
print('    multiple-choice questions (with repeats across streams) of the 20 streams asked about those videos:', nq)
TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); tstem = {pc['stem'] for s in TS for pc in s['pieces']}
print('    VideoMarathon train-pool videos that are Vript videos:', {s: sorted(vsplit[x]) for s in tstem for x in vsplit if base(s) in x})
# E2. stage-1 validation: is the "other" segment from the same source video / the same segment?
TD4 = f'{R}/r104/tiles'; VA = []
def seg_video(o, t):   # source video of 30-s segment t of a Vript stream: via the stream's tiles (chunk spans) and segs (chunk ranges per video)
    a, b = o['tiles'][t][0], o['tiles'][t][1]; off = 0; vids = []
    for sg in o['segs']:
        n = sg['lb'] - sg['la']
        if a < off + n and b > off: vids.append((sg['video'], sg['la'] + max(a - off, 0), sg['la'] + min(b - off, n)))
        off += n
    return vids
for o in S:
    if o['split'] != 'val' or not os.path.exists(f"{TD4}/{o['stream']}.npz"): continue
    W = np.load(f"{TD4}/{o['stream']}.npz")['tile'].astype(np.float32)
    for t in range(len(W)):
        if len(o['text'][t].split()) > 6: VA.append((o['stream'], t, W[t], seg_video(o, t)))
print('E2. stage-1 validation items before the token filter and shuffle:', len(VA), '| tiles field example', S[0]['tiles'][:2], 'segs example', S[0]['segs'][:2])
random.Random(0).shuffle(VA); zf = np.load(f'{R}/r104/warm/val_final.npz'); VA4 = VA[:400]
same_order = sum(VA4[j][0] == str(zf['sid'][j]) and VA4[j][1] == int(zf['t'][j]) for j in range(min(400, len(VA4)))); print('    my reconstruction matches saved val_final order for', same_order, 'of 400 (word filter is only an approximation of the token filter)')
# use the saved order directly
idx = {(o['stream'], t): (o, t) for o in S if o['split'] == 'val' for t in range(len(o['tiles']))}; Wc = {}
def W_of(sid, t):
    if sid not in Wc: Wc[sid] = np.load(f"{TD4}/{sid}.npz")['tile'].astype(np.float32)
    return Wc[sid][t]
n = len(zf['sid']); c = collections.Counter(); cs = []
for j in range(n):
    s, t = str(zf['sid'][j]), int(zf['t'][j]); k = (j + 1) % n
    while str(zf['sid'][k]) == s: k = (k + 1) % n
    so, to = str(zf['sid'][k]), int(zf['t'][k]); va = {v for v, _, _ in seg_video(idx[(s, t)][0], t)}; vb = {v for v, _, _ in seg_video(idx[(so, to)][0], to)}
    a, b = W_of(s, t), W_of(so, to); cz = float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)); cs.append(cz); c['other_same_source_video'] += int(bool(va & vb)); c['cos_gt_0.9'] += int(cz > 0.9); c['cos_gt_0.99'] += int(cz > 0.99)
    if va & vb: c['own_lt_other_when_same_video'] += int(zf['own'][j] < zf['oth'][j])
print('    400 stage-1 validation groups:', dict(c), '| cos own vs other: mean %.3f max %.3f' % (np.mean(cs), np.max(cs)))
m = np.array([bool({v for v, _, _ in seg_video(idx[(str(zf['sid'][j]), int(zf['t'][j]))][0], int(zf['t'][j]))}) for j in range(n)])
print('    saved CE: own %.3f other %.3f none %.3f | own < other %d/400' % (zf['own'].mean(), zf['oth'].mean(), zf['non'].mean(), int((zf['own'] < zf['oth']).sum())))
print('    stage-1 checkpoints saved:', sorted(f for f in os.listdir(f'{R}/r104/warm') if f.endswith('.pt')))
# ---------------- D. prompt templates (tokenizer only)
from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B'); tk = proc.tokenizer
TXT0 = 'The following is a video stream, shown in time order.'
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre_q, post_q = tmpl.split('@@Q@@')
print('D. pre_q  =', repr(pre_q)); print('   post_q =', repr(post_q)); pq = tk.encode(pre_q, add_special_tokens=False); print('   pre_q tokens', len(pq), [tk.decode([t]) for t in pq])
x = dict(question='What is shown?', options=['a cat', 'a dog', 'a car', 'a tree'])
lvb = '\n' + x['question'] + '\n' + '\n'.join(f'{"ABCD"[i]}. {o}' for i, o in enumerate(x['options'])) + "\nAnswer with the option's letter from the given choices directly." + post_q
val = '\n' + x['question'] + '\n' + '\n'.join(f'{"ABCDE"[i]}. {o}' for i, o in enumerate(x['options'])) + "\nAnswer with the option's letter from the given choices directly." + post_q
print('   LVBench suffix text == validation/training prompt text (4 options):', lvb == val, '| token ids equal:', tk.encode(lvb, add_special_tokens=False) == tk.encode(val, add_special_tokens=False))
e = lambda L: tk.encode(L, add_special_tokens=False)
print('   letter token ids: plain', {L: e(L) for L in 'ABCDE'}, '| with leading space', {L: e(' ' + L) for L in 'ABCDE'})
print('   last tokens of the prompt (what the letter follows):', [tk.decode([t]) for t in tk.encode(lvb, add_special_tokens=False)[-8:]])
# stream tokenisation of the prefix + first timestamp
tm2 = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': TXT0}, {'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
print('   stream template head:', repr(tm2[:140]))
