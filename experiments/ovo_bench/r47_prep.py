"""ovo-47 prep (CPU): (1) per-video seed index of the original store A run (ovo-03 grouped main: lvb_main 6 parts on lvb_mcq76_stream,
lvb_topup 4 parts on lvb_full_stream + lvb_topup_videos) for all 103 LVBench videos; (2) ovo-18 per-video seed index (12 parts on lvb_full_stream);
(3) coverage of reference readings; (4) saved ovo-18 record cut to question time vs ovo-18 live 'rec' n_text (token counts)."""
import json, math, glob, re, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
def parts(qfile, nparts, vidfile=None):
    Q = [json.loads(l) for l in open(B + '/' + qfile)]; byv = {}
    for x in Q: byv.setdefault(x['video_rel'], []).append(x)
    need = {v: max(nvis(x['realtime']) for x in qs) for v, qs in byv.items()}
    if vidfile:
        keep = set(l.strip() for l in open(B + '/' + vidfile) if l.strip()); need = {v: n for v, n in need.items() if v in keep}
    order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * nparts; assign = [[] for _ in range(nparts)]
    for v in order:
        j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
    return [sorted(a, key=lambda v: (-need[v], v)) for a in assign]
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
Qf = [json.loads(l) for l in open(B + '/data/lvb_full_stream.jsonl')]; allv = sorted(set(x['video_rel'] for x in Qf)); ids = set(x['id'] for x in Qf)
P('full LVBench', len(Qf), 'q', len(allv), 'videos')
A = parts('data/lvb_mcq76_stream.jsonl', 6); T = parts('data/lvb_full_stream.jsonl', 4, 'data/lvb_topup_videos.txt')
SI = {}; src = {}
for nm, PP, pat in (('main', A, 'lvb_main/store_use_b0_M8192_p%d.jsonl'), ('topup', T, 'lvb_topup/store_use_b0_M8192_p%d.jsonl')):
    for p, a in enumerate(PP):
        f = B + '/results/' + pat % p; got = [r['video'] for r in rows(f) if r.get('kind') == 'video']
        P(nm, p, 'videos', len(a), 'video rows match', set(got) == set(a), len(got))
        for v in a:
            if v in allv:
                assert v not in SI or nm == 'topup', v
                SI[v] = a.index(v); src[v] = (nm, p)
P('seed index covers', len(SI), 'of', len(allv), 'missing', [v for v in allv if v not in SI])
# store A original main reading for all questions
orig = {}
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    if not os.path.isfile(f): continue
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('reading') == 'main' and r['id'] in ids:
            if r['id'] in orig and src.get(r['video'], ('', ''))[0] == 'topup' and '/lvb_main/' in f: continue
            orig[r['id']] = r
P('store A original main rows for', len(orig), 'of', len(ids), 'questions; acc', round(100 * np.mean([orig[i]['correct'] for i in orig]), 2))
# ovo-18
S18 = parts('data/lvb_full_stream.jsonl', 12); SI18 = {}
for p, a in enumerate(S18):
    for v in a: SI18[v] = a.index(v)
s18 = collections.defaultdict(dict)
for f in glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'):
    pi = int(re.search(r'kf_p(\d+)', f)[1])
    for r in rows(f):
        if r.get('kind') == 'q': s18[r['reading']][r['id']] = r
        if r.get('kind') == 'video': assert r['video'] in S18[pi], (f, r['video'])
P('ovo-18 readings', {k: len(v) for k, v in s18.items() if k in ('main', 'rec', 'rec_m')})
P('ovo-18 acc main', round(100 * np.mean([r['correct'] for r in s18['main'].values()]), 2), 'rec', round(100 * np.mean([r['correct'] for r in s18['rec'].values()]), 2))
json.dump(SI, open(B + '/r47_seed_index.json', 'w')); json.dump(SI18, open(B + '/r47_s18_seed_index.json', 'w'))
# (4) cut saved record vs live n_text
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/data/gpfs/projects/punim2888/models/Qwen3.5-9B')
NOTE_HEAD = 'Notes written while watching earlier parts of the video:\n'; LETTERS = 'ABCDE'
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
def rec_at(v, k):
    R_ = json.load(open(f'{B}/results/lvb_s18/rec/{v}.json')); keep = []
    for ln in R_['record'].split('\n'):
        m_ = re.match(r'From (\d+):(\d+) to (\d+):(\d+):', ln)
        if m_ and int(m_[3]) * 60 + int(m_[4]) <= k + 1: keep.append(ln)
    return '\n'.join(keep), R_
eq = 0; dif = []; cut = 0; empty = 0
for x in Qf:
    r = s18['rec'].get(x['id'])
    if r is None: continue
    k = nvis(x['realtime']) - 1; txt, R_ = rec_at(x['video_rel'], k); cut += int(txt != R_['record'])
    if not txt: empty += 1; continue
    notes = NOTE_HEAD + txt + '\n'; qq = qtext(x)
    n = len(tok.encode('\n' + notes + qq, add_special_tokens=False)) - len(tok.encode('\n' + qq, add_special_tokens=False))
    if n == r['n_text']: eq += 1
    else: dif.append((x['id'], x['video_rel'], k, n, r['n_text']))
P('saved record cut to question time vs ovo-18 live rec: equal token count', eq, 'differ', len(dif), 'empty', empty, 'cut (shorter than final)', cut)
P('differ examples', dif[:15])
if dif: P('abs token diff median', float(np.median([abs(a[3] - a[4]) for a in dif])), 'max', max(abs(a[3] - a[4]) for a in dif))
os.makedirs(B + '/results/r47', exist_ok=True); open(B + '/results/r47/prep_r47.txt', 'w').write('\n'.join(out) + '\n')
