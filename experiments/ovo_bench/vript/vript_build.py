"""ovo-104 data step 4 (CPU): ~40-min training streams from the 600 selected Vript videos + 30-s segment description targets.
The selected videos are 17-175 min long (median 19 min), so each video is cut into excerpts of about 10 min (multiples of 30 s) and every
stream joins 4 excerpts from 4 different videos (train and validation videos kept apart; leftovers dropped). Segment t of a stream = stream
seconds [30t, 30t+30), always inside one excerpt. Target text of a segment = caption.content of every Vript clip (scene) whose span overlaps
the segment's 30 s in the source video, joined in time order with a space, shortened to about 200 Qwen3.5 tokens by proportional truncation (vript_text.prop_trunc: every clip keeps its opening sentences, so the
whole 30 s is covered; no title, no voice-over). 'clips' keeps the full overlapping captions per segment (used to build merged-group targets).
Output data/vript/streams.json."""
import json, os, re, collections, numpy as np
from transformers import AutoTokenizer
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript'; NTOK = 200; EXL = 600; PER = 4
tok = AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B')
sel = json.load(open(f'{D}/sel600.json')); SV = {x['vid']: x for x in sel}
cap = {}
for l in open(f'{D}/vript_captions/vript_long_videos_captions.jsonl'):
    x = json.loads(l); v = x['meta']['video_id']
    if v in SV: cap[x['clip_id']] = x['caption']['content'].strip()
def ts(s): h, m, s_ = s.split(':'); return int(h) * 3600 + int(m) * 60 + float(s_)
CL = {}
for v in SV:
    cm = json.load(open(f'{D}/cutmeta/{v}.json'))['clips']; L = []
    for c in cm:
        cid = c['clip_id'].rsplit('.', 1)[0]
        if cid in cap: L.append((ts(c['span'][0]), ts(c['span'][1]), cap[cid]))
    CL[v] = sorted(L)
from vript_text import prop_trunc
def text_for(v, a, b):
    cl = [c for s, e, c in CL[v] if s < b and e > a]; t = prop_trunc(tok, cl, NTOK)
    return t, len(tok.encode(t, add_special_tokens=False)), cl
rng = np.random.default_rng(104); streams = []; sid = 0; stats = collections.Counter()
for split in ('train', 'val'):
    ex = []
    for x in sel:
        if x['split'] != split: continue
        U = int((x['duration'] - 1) // 30) * 30; n = max(1, int(round(U / EXL))); nt = U // 30; cut = np.linspace(0, nt, n + 1).round().astype(int) * 30
        ex += [(x['vid'], int(cut[i]), int(cut[i + 1])) for i in range(n) if cut[i + 1] > cut[i]]
    rng.shuffle(ex); pool = list(ex)
    while True:
        pick, used = [], set()
        for e in list(pool):
            if e[0] not in used: pick.append(e); used.add(e[0])
            if len(pick) == PER: break
        if len(pick) < PER: break
        for e in pick: pool.remove(e)
        segs, k0, tiles, texts, nt_, clips = [], 0, [], [], [], []
        for v, la, lb in pick:
            segs.append(dict(video=v, la=la, lb=lb, k0=k0, k1=k0 + lb - la))
            for a in range(la, lb, 30):
                tx, n_, cl = text_for(v, a, a + 30); tiles.append((k0 + a - la, k0 + a - la + 30)); texts.append(tx); nt_.append(n_); clips.append(cl); stats['empty'] += int(n_ == 0)
                stats['clips'] += len(cl); stats['tiles'] += 1
            k0 += lb - la
        streams.append(dict(stream=f'v{sid:04d}', split=split, nC=k0, segs=segs, tiles=tiles, kend=[b - 1 for a, b in tiles], text=texts, ntok=nt_, clips=clips)); sid += 1
    stats[split + '_left'] = len(pool)
for split in ('train', 'val'):
    S = [o for o in streams if o['split'] == split]
    if S: print(split, 'streams', len(S), 'videos', len({s['video'] for o in S for s in o['segs']}), 'minutes median/min/max', np.median([o['nC'] for o in S]) / 60, min(o['nC'] for o in S) / 60, max(o['nC'] for o in S) / 60,
                'segments', sum(len(o['tiles']) for o in S), 'target tokens median', np.median([n for o in S for n in o['ntok']]))
print(dict(stats)); json.dump(streams, open(f'{D}/streams.json', 'w'))
o = streams[0]; print('example', o['stream'], o['segs'][0], '|', o['text'][0][:400])
