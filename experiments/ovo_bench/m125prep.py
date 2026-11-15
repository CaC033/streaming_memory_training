"""ovo-125 data step 1 (CPU; Qwen3.5 tokenizer only). Stage-1 training segments = exactly ovo-104's: the 151 Vript training streams whose WeMM
vectors existed for ovo-104 (results/r104/tiles/<stream>.npz written before 2026-11-14; the four streams encoded on 2026-11-15 by cancelled jobs
are left out), every 30-s segment whose description target has more than 8 tokens (m104h.items('train')) -> 11,647 segments (asserted).
Removed from training: segments of the VideoMarathon validation-stream videos that are Vript training videos (bug check 2026-11-15, item P7:
3PMwvq6VTjU, plus the two in unselected validation streams, 253DiiFjVak and -xyxuv6w6RE). Held out for checkpoint selection: source videos drawn
at random (seed 125) until their segments number at least 740 (about 10 streams); no segment of a held-out video is trained on.
Sentences: per segment up to 4 sentences of its own description (whole sentences ending with . ! ?, 8-40 Qwen tokens, evenly spaced over the
description); VideoMarathon option statements = the option texts of the 2,221 multiple-choice TRAINING questions (at least 4 words, ends with a
full stop, at most 40 tokens; questions about Vript validation videos left out). -> results/r125/segs.json, sents.json"""
import json, os, re, time, random, collections, numpy as np
from transformers import AutoTokenizer
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD = f'{B}/results/r125'; os.makedirs(f'{OD}/logs', exist_ok=True); TD4 = f'{B}/results/r104/tiles'
tok = AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B'); SENT = re.compile(r'(?<=[.!?])\s+'); EOS = tok.convert_tokens_to_ids('<|im_end|>'); CUT = time.mktime((2026, 11, 14, 0, 0, 0, 0, 0, -1))
S = json.load(open(f'{B}/data/vript/streams.json')); TR = [o for o in S if o['split'] == 'train' and os.path.exists(f"{TD4}/{o['stream']}.npz") and os.path.getmtime(f"{TD4}/{o['stream']}.npz") < CUT]
late = sorted(o['stream'] for o in S if o['split'] == 'train' and os.path.exists(f"{TD4}/{o['stream']}.npz") and os.path.getmtime(f"{TD4}/{o['stream']}.npz") >= CUT)
VV = {g['video'] for o in S if o['split'] == 'val' for g in o['segs']}; P7 = ['3PMwvq6VTjU', '253DiiFjVak', '-xyxuv6w6RE']; SEG = []; st = collections.Counter(streams=len(TR), streams_left_out_encoded_later=len(late))
for o in TR:
    for t, (ta, tb) in enumerate(o['tiles']):
        if len(tok.encode(o['text'][t], add_special_tokens=False)[:216] + [EOS]) <= 8: st['dropped_short_target'] += 1; continue
        g = next(g for g in o['segs'] if g['k0'] <= ta < g['k1']); SEG.append(dict(stream=o['stream'], t=t, video=g['video'], a=g['la'] + ta - g['k0'], text=o['text'][t]))
assert len(SEG) == 11647 and len(TR) == 151, (len(SEG), len(TR)); st['segments_ovo104'] = len(SEG); st['videos_ovo104'] = len({x['video'] for x in SEG})
for v in P7: st[f'removed_{v}'] = sum(int(x['video'] == v) for x in SEG)
SEG = [x for x in SEG if x['video'] not in P7]; assert not ({x['video'] for x in SEG} & VV); vids = sorted({x['video'] for x in SEG}); random.Random(125).shuffle(vids); cnt = collections.Counter(x['video'] for x in SEG); held, nh = [], 0
for v in vids:
    if nh >= 740: break
    held.append(v); nh += cnt[v]
HS = set(held); SENTS = []; IX = {}
def sid(s, kind, video):
    if s not in IX: IX[s] = len(SENTS); SENTS.append(dict(s=s, n=len(tok.encode(s, add_special_tokens=False)), kind=kind, video=video))
    return IX[s]
for x in SEG:
    x['split'] = 'held' if x['video'] in HS else 'train'; q = []
    for s_ in (SENT.split(x['text']) if x['text'] else []):
        s_ = s_.strip()
        if s_ and s_[-1] in '.!?' and 8 <= len(tok.encode(s_, add_special_tokens=False)) <= 40 and s_ not in q: q.append(s_)
    if len(q) > 4: q = [q[int(round(u))] for u in np.linspace(0, len(q) - 1, 4)]
    x['own'] = [sid(s_, 'vript', x['video']) for s_ in q]; st[f'own_sentences_{len(q)}'] += 1
nv = len(SENTS); Q = json.load(open(f'{B}/data/vmt/qa_final.json')); TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); tid = {q['id'] for s in TS for q in s['qs'] if q['fmt'] == 'mc'}; nq = 0
for x in Q:
    if x['id'] not in tid or x.get('yid') in VV or x.get('stem') in VV: continue
    nq += 1
    for o in x['options']:
        o = o.strip()
        if len(o.split()) >= 4 and o.endswith('.') and len(tok.encode(o, add_special_tokens=False)) <= 40: sid(o, 'vmt', x.get('yid') or x['stem'])
st.update(segments=len(SEG), train_segments=sum(int(x['split'] == 'train') for x in SEG), held_segments=sum(int(x['split'] == 'held') for x in SEG), train_videos=len({x['video'] for x in SEG if x['split'] == 'train'}), held_videos=len(HS),
          vript_sentences=nv, vmt_statements=len(SENTS) - nv, vmt_questions_used=nq, vmt_train_questions=len(tid), sentences=len(SENTS), vript_sentence_tokens_mean=round(float(np.mean([s['n'] for s in SENTS[:nv]])), 2), vmt_statement_tokens_mean=round(float(np.mean([s['n'] for s in SENTS[nv:]])), 2))
json.dump(dict(stats=dict(st), streams=[o['stream'] for o in TR], late=late, held_videos=held, removed_videos=P7, segs=SEG), open(f'{OD}/segs.json', 'w'), ensure_ascii=False); json.dump(SENTS, open(f'{OD}/sents.json', 'w'), ensure_ascii=False)
print(json.dumps(dict(st), indent=1)); print('late', late); print('example', SEG[0]['own'], [SENTS[i]['s'] for i in SEG[0]['own']][:2], '| vmt', SENTS[nv]['s'])
