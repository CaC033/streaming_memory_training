"""ovo-143 key probe: m142p.py (ovo-142, itself m131p/m119p unchanged) run with ONE change, the training questions.
TRAINSET=new: training streams = one stream per downloaded long Panda-70M YouTube video (data/panda300, lead's choice A: the whole video), WeMM 30-s
segments results/r143/tiles/<yid>.npz (m143w.py), no splicing; > 51 segments merged with groups_for / sec_mean exactly as LVBench (keys of all
segments written at their own slots by kv_batched, then group means); question read position QMP + 10 T (T = segments), as LVBench. Questions =
data/panda300/qa143.json (vmt_build / vmt_select rules); evidence segments = segments overlapping (ev_a, min(ev_b, nC)) as vmt_streams.py; evidence
groups = groups holding one; skipped: evidence starting at or after the video end, evidence covering every group (m119p's rule). Held-out = m119p's
own rule (10% of the training videos, random.Random(119)), so fit / held-out never share a video. No WeMM ambiguity filter on the questions (the old
training streams had one); its pass flag is recorded per question. P3 uses the WeMM question-text vectors results/r143/text/<yid>.npz.
TRAINSET=old: m142p.py unchanged (paired reference and smoke check: answer-position P1 on LVBench must give ovo-142's 0.075).
TRAINSET=oldsub: the old fit questions randomly subsampled (random.Random(143)) to the new run's fit count (read from <OUT new>/last/probe.json);
time limit 0 so only the main rows run (P1 / P2 / P0 / P3), no per-layer rows or curves.
All runs also save per-question ranks for the held-out set (sel) with P0 / P1 / P2 and the flags last (an evidence group is the stream's last group)
and amb (WeMM ambiguity filter pass; -1 = not computed).
Env: TRAINSET, OUT143 (default results/r143/<TRAINSET>), SMOKE=1 as m142p."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TRAINSET = os.environ.get('TRAINSET', 'new'); OUT143 = os.environ.get('OUT143', f'results/r143/{TRAINSET}')
os.environ['OUT142'] = OUT143; SRC142 = open(f'{HERE}/m142p.py').read()
L_P = "P = P119.replace(AR, f\"sys.argv = ['m119.py', '--mode', 'lib', '--out', '{OUT142}']\").replace(EX, \"exec(compile(S142, f'{HERE}/m119.py', 'exec'), globals())\")\n"
assert SRC142.count(L_P) == 1; SRC = SRC142.replace(L_P, L_P + "P = PATCH143(P)\n")
RK0 = """    RK = dict(variant=VAR, qs={s_: [dict(i=int(i), stem=QS[int(i)]['stem'], ng=QS[int(i)]['ng'], npos=len(QS[int(i)]['pos'])) for i in I[s_].tolist()] for s_ in ('val', 'lvb')},
              P1=dict(val=ranks(m1, I['val']), lvb=ranks(m1, I['lvb'])), P2=dict(val=ranks(m2, I['val']), lvb=ranks(m2, I['lvb'])))
"""
RK1 = """    m0r, _ = fit(P0, I['fit'], [1e-1], [0.0], epochs=20); SETS143 = ('sel', 'val', 'lvb')
    RK = dict(variant=VAR, trainset=TRAINSET, qs={s_: [dict(i=int(i), stem=QS[int(i)]['stem'], ng=QS[int(i)]['ng'], npos=len(QS[int(i)]['pos']), qid=str(QS[int(i)].get('qid', QS[int(i)]['x'].get('id', ''))),
              last=int(QS[int(i)]['ng'] - 1 in QS[int(i)]['pos']), amb=int(QS[int(i)].get('amb', -1)), whole=int(QS[int(i)]['x'].get('whole', -1))) for i in I[s_].tolist()] for s_ in SETS143},
              P0={s_: ranks(m0r, I[s_]) for s_ in SETS143}, P1={s_: ranks(m1, I[s_]) for s_ in SETS143}, P2={s_: ranks(m2, I[s_]) for s_ in SETS143})
"""
assert SRC.count(RK0) == 1; SRC = SRC.replace(RK0, RK1)
OLD_TR = """TS, SEC, items, info = train_data(); OUT['train_data'] = info; print('P DATA', json.dumps(info), round(el()), flush=True)
for si in sorted(SEC):
    T = TS[si]['nT']; add_stream(('tr', si), W_of(TS[si]), [[t] for t in range(T)], {li: SEC[si][li][0] for li in FULL})
del SEC; torch.cuda.empty_cache()
"""
NEW_TR = """_C143 = __import__('collections'); INFO143 = _C143.Counter(); QV143 = {}; NEWI = []
for x in json.load(open(f'{B}/data/panda300/qa143.json')): QV143.setdefault(x['yid'], []).append(x)
_LVY = set(VALL); _nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
for y in sorted(QV143):
    ft, fx = f'{B}/results/r143/tiles/{y}.npz', f'{B}/results/r143/text/{y}.npz'
    if not (os.path.exists(ft) and os.path.exists(fx)): INFO143['videos_without_tiles'] += 1; INFO143['questions_without_tiles'] += len(QV143[y]); continue
    if y in VAL_STEMS or y in _LVY: INFO143['videos_in_val_or_lvbench_skipped'] += 1; INFO143['questions_in_val_or_lvbench_skipped'] += len(QV143[y]); continue
    z = np.load(ft); W = z['tile'].astype(np.float32); sp = np.array(z['tiles'], float); nC = int(z['nC']); T = len(W); G = groups_for(T); assert int(z['E']) == nC and sp[-1, 1] == nC, (y, z['E'], nC)
    tx = np.load(fx); tix = {str(i): j for j, i in enumerate(tx['ids'])}; offs = np.concatenate([[0], np.cumsum(tx['nopt'])]); Wn = _nrm(W)
    KV_full = kv_batched(W, range(T)); add_stream(('tr', y), W, G, {li: None for li in FULL}); INFO143['videos'] += 1; INFO143['segments'] += T; INFO143['videos_merged'] += int(T > len(G))
    for x in QV143[y]:
        if x['ev'][0] >= nC: INFO143['evidence_after_end'] += 1; continue
        a, b = x['ev'][0], min(x['ev'][1], nC); hit = np.where((sp[:, 0] < b) & (sp[:, 1] > a))[0].tolist(); evg = sorted({g for g, mem in enumerate(G) if set(mem) & set(hit)})
        j = tix[x['id']]; O = _nrm(tx['tqo'][offs[j]:offs[j + 1]].astype(np.float32)); best = (Wn @ O.T).max(0); amb = int(best[x['gt']] >= np.delete(best, x['gt']).max())
        NEWI.append(dict(id=x['id'], x=dict(x, ev=[a, b]), y=y, T=T, ng=len(G), evg=evg, last=int(len(G) - 1 in evg), amb=amb, tq=tx['tq'][j].astype(np.float32)))
del KV_full; torch.cuda.empty_cache()
INFO143['questions'] = len(NEWI); INFO143['last_group_evidence'] = sum(it['last'] for it in NEWI); INFO143['amb_pass'] = sum(it['amb'] for it in NEWI); INFO143['whole_tag'] = sum(it['x']['whole'] for it in NEWI)
OUT['train_data'] = dict(INFO143); print('P DATA', json.dumps(dict(INFO143)), round(el()), flush=True)
"""
OLD_Q = """for it in items:
    if len(it['ev']) >= it['nT']: skip['train_full'] += 1; continue
    QS.append(dict(set='tr', row=SROW[('tr', it['si'])], ng=it['nT'], pos=it['ev'], x=it['x'], mp=QMP + GWS * it['nT'], stem=it['x']['stem'], tq=tq_of(it['x']['stem'], it['id'])))
"""
NEW_Q = """for it in NEWI:
    if len(it['evg']) >= it['ng']: skip['train_full'] += 1; continue
    QS.append(dict(set='tr', row=SROW[('tr', it['y'])], ng=it['ng'], pos=it['evg'], x=it['x'], mp=QMP + GWS * it['T'], stem=it['y'], tq=it['tq'], amb=it['amb'], qid=it['id']))
"""
OLD_I = "OUT['n'] = {k: int(len(v)) for k, v in I.items()};"
SUB_I = ("NFIT143 = json.load(open(f\"{HERE}/{os.environ.get('NEWOUT143', 'results/r143/new')}/last/probe.json\"))['n']['fit']; "
         "_fl = sorted(I['fit'].tolist()); I['fit'] = torch.tensor(sorted(random.Random(143).sample(_fl, NFIT143)), device=DEV); OUT['oldsub_from'] = len(_fl); print('P OLDSUB', len(_fl), '->', NFIT143, flush=True)\n")
def PATCH143(P):
    if TRAINSET == 'new':
        assert P.count(OLD_TR) == 1 and P.count(OLD_Q) == 1; P = P.replace(OLD_TR, NEW_TR).replace(OLD_Q, NEW_Q)
    elif TRAINSET == 'oldsub':
        assert P.count(OLD_I) == 1 and P.count('LIMIT = 15.0 * 60') == 1; P = P.replace(OLD_I, SUB_I + OLD_I).replace('LIMIT = 15.0 * 60', 'LIMIT = 0.0')
    else: assert TRAINSET == 'old', TRAINSET
    print('M143 trainset', TRAINSET, 'out', OUT143, flush=True); return P
__file__ = f'{HERE}/m142p.py'
exec(compile(SRC, f'{HERE}/m142p.py', 'exec'), globals())
