"""t002 data step 1 (CPU; Qwen3.5 tokenizer only) = m125prep.py generalised to all Vript training streams.
Stage-1 training segments: every 30-s segment of every TRAINING stream of streams.json (default: all of them; each must have
T002_DATA/tiles/<stream>.npz unless --allow_missing, which skips streams without a tile file) whose description target has more than 8 tokens.
Removed: segments of the three Vript training videos that are also VideoMarathon validation videos (3PMwvq6VTjU, 253DiiFjVak, -xyxuv6w6RE);
asserted: no segment of a Vript validation-stream video. No held-out split (the B2 recipe): every segment gets split 'train'.
Sentences: per segment up to 4 sentences of its own description (whole sentences ending with . ! ?, 8-40 Qwen tokens, evenly spaced over the
description); then the VideoMarathon option statements of vmt_option_sentences.json (the 3,103 kind 'vmt' entries of ovo-125's sents.json, in
their order, with the video each one is about; = the option texts of the 2,221 multiple-choice TRAINING questions, at least 4 words, ending with a
full stop, at most 40 tokens, questions about Vript validation videos left out). A statement identical to a Vript sentence already listed is
not added twice (same dedup as m125prep).
--streams a,b,c or @file restricts the stream list (used for the equality check against ovo-125's 151 streams).
-> $T002_OUT/prep/segs.json, sents.json"""
import json, os, re, time, random, collections, argparse, numpy as np
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--streams', default=''); ap.add_argument('--allow_missing', action='store_true'); ap.add_argument('--out', default='')
A = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ['T002_DATA']; TD4 = os.environ.get('T002_TILES', f'{DATA}/tiles')
OD = A.out or f"{os.environ['T002_OUT']}/prep"; os.makedirs(OD, exist_ok=True)
tok = AutoTokenizer.from_pretrained(os.environ['QWEN_PATH']); SENT = re.compile(r'(?<=[.!?])\s+'); EOS = tok.convert_tokens_to_ids('<|im_end|>')
S = json.load(open(f'{DATA}/streams.json')); TR = [o for o in S if o['split'] == 'train']
if A.streams:
    keep = [l.strip() for l in open(A.streams[1:])] if A.streams.startswith('@') else A.streams.split(','); keep = {s for s in keep if s}
    TR = [o for o in TR if o['stream'] in keep]; assert len(TR) == len(keep), (len(TR), len(keep))
miss = [o['stream'] for o in TR if not os.path.exists(f"{TD4}/{o['stream']}.npz")]
assert A.allow_missing or not miss, f'{len(miss)} training streams have no tile file (run encode_segments.py first, or pass --allow_missing): {miss[:10]}'
TR = [o for o in TR if o['stream'] not in set(miss)]
VV = {g['video'] for o in S if o['split'] == 'val' for g in o['segs']}; P7 = ['3PMwvq6VTjU', '253DiiFjVak', '-xyxuv6w6RE']; SEG = []; st = collections.Counter(streams=len(TR), streams_missing_tiles=len(miss))
for o in TR:
    for t, (ta, tb) in enumerate(o['tiles']):
        if len(tok.encode(o['text'][t], add_special_tokens=False)[:216] + [EOS]) <= 8: st['dropped_short_target'] += 1; continue
        g = next(g for g in o['segs'] if g['k0'] <= ta < g['k1']); SEG.append(dict(stream=o['stream'], t=t, video=g['video'], a=g['la'] + ta - g['k0'], text=o['text'][t]))
st['segments_before_removal'] = len(SEG); st['videos_before_removal'] = len({x['video'] for x in SEG})
for v in P7: st[f'removed_{v}'] = sum(int(x['video'] == v) for x in SEG)
SEG = [x for x in SEG if x['video'] not in P7]; assert not ({x['video'] for x in SEG} & VV)
SENTS = []; IX = {}
def sid(s, kind, video):
    if s not in IX: IX[s] = len(SENTS); SENTS.append(dict(s=s, n=len(tok.encode(s, add_special_tokens=False)), kind=kind, video=video))
    return IX[s]
for x in SEG:
    x['split'] = 'train'; q = []
    for s_ in (SENT.split(x['text']) if x['text'] else []):
        s_ = s_.strip()
        if s_ and s_[-1] in '.!?' and 8 <= len(tok.encode(s_, add_special_tokens=False)) <= 40 and s_ not in q: q.append(s_)
    if len(q) > 4: q = [q[int(round(u))] for u in np.linspace(0, len(q) - 1, 4)]
    x['own'] = [sid(s_, 'vript', x['video']) for s_ in q]; st[f'own_sentences_{len(q)}'] += 1
nv = len(SENTS); VM = json.load(open(f'{HERE}/vmt_option_sentences.json'))['sentences']
for e in VM:
    if e['video'] not in VV: sid(e['s'], 'vmt', e['video'])
st.update(segments=len(SEG), train_segments=len(SEG), train_videos=len({x['video'] for x in SEG}), vript_sentences=nv, vmt_statements=len(SENTS) - nv, sentences=len(SENTS),
          vript_sentence_tokens_mean=round(float(np.mean([s['n'] for s in SENTS[:nv]])), 2), vmt_statement_tokens_mean=round(float(np.mean([s['n'] for s in SENTS[nv:]])), 2))
json.dump(dict(stats=dict(st), streams=[o['stream'] for o in TR], missing=miss, held_videos=[], removed_videos=P7, segs=SEG), open(f'{OD}/segs.json', 'w'), ensure_ascii=False); json.dump(SENTS, open(f'{OD}/sents.json', 'w'), ensure_ascii=False)
print(json.dumps(dict(st), indent=1)); print('example', SEG[0]['own'], [SENTS[i]['s'] for i in SEG[0]['own']][:2], '| vmt', SENTS[nv]['s'] if len(SENTS) > nv else None)
