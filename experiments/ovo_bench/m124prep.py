"""ovo-124 item construction (CPU, no model; Qwen3.5 tokenizer only for token counts). Vript validation streams (data/vript/streams.json, split
'val', WeMM 30-s vectors results/r104/tiles/<stream>.npz). A segment = 30 s [a, a+30) of one source video; its description = o['text'][t] (the
stage-1 target of m104h.py); its scenes = the Vript clips overlapping the 30 s (spans from data/vript/cutmeta, captions as vript_build.py).
Sentence pool of a segment: the sentences of its description (split as vript_text.SENT) that are a whole sentence of one of its scenes' captions,
end with . ! or ?, and have 8-40 Qwen tokens; ordered by the scene's overlap with the 30 s (largest first), then by position.
OWN sentence = the first sentence of the pool (first qualifying sentence of the scene with the largest overlap that has one).
A wrong sentence is taken from another segment's pool; never a sentence that occurs in the own segment's description or in a caption of a scene
overlapping the own segment, never from a scene overlapping the own segment, never a sentence already used in the item; within the wrong segment:
the first pool sentence whose token count is within +-30 % of the own sentence's, otherwise the one closest in length (len_ok = 0).
 N1: a segment of another source video (random order, seed 124 per item; the first that gives a length-matched sentence);
 N2: a segment of the SAME source video, at least 2 segments (60 s) away, sharing no scene with the own segment (random order, same rule);
 N3: the segment of another source video whose WeMM vector has the highest cosine with the own segment's vector (the next one if it has no
     usable sentence).
Items = segments with an own sentence and all three wrong sentences; 600 drawn at random (seed 124) if more. -> results/r124/items.json"""
import json, os, re, random, collections, numpy as np
from transformers import AutoTokenizer
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/data/vript'; OD = f'{B}/results/r124'; os.makedirs(OD, exist_ok=True); NITEM = 600
tok = AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-2B'); SENT = re.compile(r'(?<=[.!?])\s+')
S = [o for o in json.load(open(f'{D}/streams.json')) if o['split'] == 'val' and os.path.exists(f"{B}/results/r104/tiles/{o['stream']}.npz")]; VV = {g['video'] for o in S for g in o['segs']}; cap = {}
VRE = re.compile('|'.join(re.escape(v) for v in sorted(VV)))
for l in open(f'{D}/vript_captions/vript_long_videos_captions.jsonl'):
    if not VRE.search(l): continue
    x = json.loads(l)
    if x['meta']['video_id'] in VV: cap[x['clip_id']] = x['caption']['content'].strip()
def ts(s): h, m, s_ = s.split(':'); return int(h) * 3600 + int(m) * 60 + float(s_)
CL = {}
for v in VV:
    L = []
    for c in json.load(open(f'{D}/cutmeta/{v}.json'))['clips']:
        cid = c['clip_id'].rsplit('.', 1)[0]
        if cid in cap: L.append((ts(c['span'][0]), ts(c['span'][1]), cap[cid]))
    CL[v] = sorted(L)
SEG = []; bad = 0
for o in S:
    W = np.load(f"{B}/results/r104/tiles/{o['stream']}.npz")['tile'].astype(np.float32)
    for t, (ta, tb) in enumerate(o['tiles']):
        g = next(g for g in o['segs'] if g['k0'] <= ta < g['k1']); v = g['video']; a = g['la'] + ta - g['k0']; cl = [(s, e, c) for s, e, c in CL[v] if s < a + 30 and e > a]; bad += int([c for s, e, c in cl] != o['clips'][t])
        ov = [min(e, a + 30) - max(s, a) for s, e, c in cl]; order = sorted(range(len(cl)), key=lambda i: (-ov[i], i)); rank = {i: r for r, i in enumerate(order)}; split = [[x.strip() for x in SENT.split(c)] for s, e, c in cl]; pool = []
        for p, s_ in enumerate(SENT.split(o['text'][t]) if o['text'][t] else []):
            s_ = s_.strip()
            if not s_ or s_[-1] not in '.!?': continue
            n = len(tok.encode(s_, add_special_tokens=False)); src = [i for i in range(len(cl)) if s_ in split[i]]
            if 8 <= n <= 40 and src: i = min(src, key=lambda i: rank[i]); pool.append(dict(s=s_, n=n, scene=i, rank=rank[i], pos=p, overlap=round(ov[i], 2)))
        SEG.append(dict(stream=o['stream'], t=t, video=v, a=a, W=W[t] / np.linalg.norm(W[t]), text=o['text'][t], scenes=[(v, s, e) for s, e, c in cl], caps=[c for s, e, c in cl], pool=sorted(pool, key=lambda q: (q['rank'], q['pos']))))
assert len({(x['video'], x['a']) for x in SEG}) == len(SEG)
WM = np.stack([x['W'] for x in SEG]); COS = WM @ WM.T; vid = np.array([x['video'] for x in SEG])
def pick(i, j, used):
    own = SEG[i]['pool'][0]; osc = set(SEG[i]['scenes']); c = [q for q in SEG[j]['pool'] if q['s'] not in SEG[i]['text'] and q['s'] not in used and SEG[j]['scenes'][q['scene']] not in osc and not any(q['s'] in cp for cp in SEG[i]['caps'])]
    if not c: return None
    inr = [q for q in c if 0.7 * own['n'] <= q['n'] <= 1.3 * own['n']]; q = inr[0] if inr else min(c, key=lambda q: abs(q['n'] - own['n']))
    return dict(seg=j, stream=SEG[j]['stream'], t=SEG[j]['t'], video=SEG[j]['video'], a=SEG[j]['a'], sent=q['s'], ntok=q['n'], len_ok=int(bool(inr)), scene_rank=q['rank'], pos=q['pos'], seg_cos=round(float(COS[i, j]), 4))
def first(i, cands, used):
    fb = None
    for j in cands:
        r = pick(i, j, used)
        if r and r['len_ok']: return r
        fb = fb or r
    return fb
ITEMS = []; st = collections.Counter(segments=len(SEG), clip_list_mismatch=bad)
for i, x in enumerate(SEG):
    if not x['pool']: st['no_own_sentence'] += 1; continue
    own = x['pool'][0]; rng = random.Random(124 * 1000003 + i); used = {own['s']}
    c1 = [j for j in range(len(SEG)) if vid[j] != x['video'] and SEG[j]['pool']]; rng.shuffle(c1); n1 = first(i, c1[:200], used)
    if n1: used.add(n1['sent'])
    c2 = [j for j in range(len(SEG)) if vid[j] == x['video'] and abs(SEG[j]['a'] - x['a']) >= 60 and SEG[j]['pool'] and not (set(SEG[j]['scenes']) & set(x['scenes']))]; rng.shuffle(c2); n2 = first(i, c2, used)
    if n2: used.add(n2['sent'])
    n3 = None; o3 = [int(j) for j in np.argsort(-COS[i]) if vid[j] != x['video']]
    for r, j in enumerate(o3[:20]):
        n3 = pick(i, j, used)
        if n3: n3['cos_rank'] = r; break
    for k, v_ in (('n1', n1), ('n2', n2), ('n3', n3)): st[f'no_{k}'] += int(v_ is None)
    if not (n1 and n2 and n3): continue
    n2['dist_segments'] = abs(n2['a'] - x['a']) // 30
    ITEMS.append(dict(seg=i, stream=x['stream'], t=x['t'], video=x['video'], a=x['a'], own=dict(sent=own['s'], ntok=own['n'], scene_rank=own['rank'], pos=own['pos'], overlap=own['overlap'], n_scenes=len(x['scenes'])), n1=n1, n2=n2, n3=n3))
st['eligible'] = len(ITEMS); st['eligible_videos'] = len({x['video'] for x in ITEMS})
if len(ITEMS) > NITEM: keep = sorted(random.Random(124).sample(range(len(ITEMS)), NITEM)); ITEMS = [ITEMS[k] for k in keep]
for k, it in enumerate(ITEMS): it['id'] = k
st['items'] = len(ITEMS); st['item_videos'] = len({x['video'] for x in ITEMS}); st['val_streams'] = len(S); st['val_videos'] = len(VV)
for k in ('n1', 'n2', 'n3'): st[f'{k}_len_ok'] = sum(it[k]['len_ok'] for it in ITEMS); st[f'{k}_seg_cos_mean'] = round(float(np.mean([it[k]['seg_cos'] for it in ITEMS])), 4); st[f'{k}_ntok_mean'] = round(float(np.mean([it[k]['ntok'] for it in ITEMS])), 2)
st['own_ntok_mean'] = round(float(np.mean([it['own']['ntok'] for it in ITEMS])), 2); st['own_from_largest_overlap_scene'] = sum(int(it['own']['scene_rank'] == 0) for it in ITEMS); st['own_first_sentence_of_description'] = sum(int(it['own']['pos'] == 0) for it in ITEMS)
st['n3_cos_rank0'] = sum(int(it['n3']['cos_rank'] == 0) for it in ITEMS); st['n2_dist_median'] = float(np.median([it['n2']['dist_segments'] for it in ITEMS])); st['items_per_video_min_max'] = [int(min(collections.Counter(it['video'] for it in ITEMS).values())), int(max(collections.Counter(it['video'] for it in ITEMS).values()))]
st['distinct_sentences'] = len({it[k]['sent'] for it in ITEMS for k in ('own', 'n1', 'n2', 'n3')})
json.dump(dict(stats=dict(st), items=ITEMS), open(f'{OD}/items.json', 'w'), ensure_ascii=False); print(json.dumps(dict(st), indent=1)); it = ITEMS[0]
for k in ('own', 'n1', 'n2', 'n3'): print(k, it[k]['ntok'], it[k].get('seg_cos'), '|', it[k]['sent'])
