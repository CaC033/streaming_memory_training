"""ovo-76 (2026-11-05) 诊断用，不作方法训练。重跑 ovo-38/40 的全记住（F）、证据片段（C）、只给问题（Q）三次答题前向（同 m39lib 主编码、
同答案后缀），在 8 个全注意力层 o_proj 的输入处（门控之后、o_proj 之前；16 头 x 256 维）存下答案后缀全部 token 的逐头注意力输出。
不跑别的视频片段与修补扫描；证据注意力份额沿用 r38/r40 已存的 attF_* / attC_*。"""
import os, sys, json, time, math, argparse, glob
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', required=True); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--smoke_video', default='')
ap.add_argument('--block', type=int, default=48); ap.add_argument('--only', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']
need = {v: max([nvis(QALL[i]['realtime']) for i in QS if QALL[i]['video_rel'] == v], default=0) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = assign[args.part] if not args.smoke else [args.smoke_video or sorted(VALL, key=lambda v: need[v])[0]]
if args.only: vids = [v for v in args.only.split(',')]
DONE = set()
for fn in glob.glob(f'{OD}/*.jsonl'):
    for l in open(fn):
        try:
            d = json.loads(l)
            if os.path.exists(f'{NPZ}/{d["id"]}.npz'): DONE.add(d['id'])
        except Exception: pass
REF = {}
for run in ['r38', 'r40']:
    for fn in sorted(glob.glob(f'{B}/results/{run}/full_p*.jsonl')):
        for l in open(fn): d = json.loads(l); REF[d['id']] = d
fo = open(OUT, 'a')
def R4(t): return [round(float(u), 4) for u in t]
def clipks(x, nC):   # = mech40.clipks
    a, b = float(x['ev_a']), float(x['ev_b']); lo = max(0, int(math.floor((a - 5) / CS))); hi = min(nC, int(math.ceil((b + 5) / CS)))
    mn = int(math.ceil(4 / CS))
    if hi - lo < mn: hi = min(nC, lo + mn); lo = max(0, hi - mn)
    e0 = int(math.floor(a / CS)); evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b / CS)))) if 0 <= k < nC]
    if not evk: evk = [min(nC - 1, max(0, e0))]
    return list(range(lo, hi)), evk
AO = {'on': False, 'h': {}}
def _pre(li):
    def h(mod, a):
        if AO['on']: AO['h'][li] = a[0][0].detach().clone()
        return None
    return h
for _li in FULL: lm.layers[_li].self_attn.o_proj.register_forward_pre_hook(_pre(_li))
def run(cache, mp, sid, chk=False):
    AO['on'] = True; AO['h'] = {}
    try: r = apass(cache, mp, sid, cap=chk)
    finally: AO['on'] = False
    ao = torch.stack([AO['h'][li] for li in FULL])       # (8, L, 4096) bf16 = 16 头 x 256 维
    if chk:   # 逐位检查：o_proj(存下的输入) == 该层注意力模块输出
        r['err'] = max(float((lm.layers[li].self_attn.o_proj(ao[j]) - r['cap'][('attn', li)]).abs().max()) for j, li in enumerate(FULL))
        r.pop('cap'); r.pop('state')
    r['ao'] = ao.cpu(); AO['h'] = {}; return r
def cuts_of(x, post):
    enc = lambda s: proc.tokenizer.encode(s, add_special_tokens=False)
    full = enc('\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + post)
    c = '\n' + x['question']; t = enc(c); ok = t == full[:len(t)]; cuts = [len(t)]
    for k, o in enumerate(x['options']):
        c += '\n' + f'{"ABCD"[k]}. {o}'; t = enc(c); ok = ok and t == full[:len(t)]; cuts.append(len(t))
    return cuts, bool(ok), len(full)
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
def one_video(vi, v, V, Bc):
    qs = [i for i in QS if QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None]
    if args.smoke: qs = qs[:args.smoke]
    t0 = time.time(); nC = V.nC; S = build_gpu(Bc); S['ks'] = Bc['ks']; assert S['post'] == post_q
    cache, mp = prefill(S, args.block); tpre = time.time() - t0
    if args.smoke: print('MEM after prefill GB %.1f (peak %.1f)' % (torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    for i in qs:
        t1 = time.time(); x = QALL[i]; assert len(x['options']) == 4; sid = suffix(x, S['post']); ks, evk = clipks(x, nC)
        Sc = build(V.frames(ks), ks, nC); cc, mpc = prefill(Sc, args.block); chk = bool(args.smoke)
        rF = run(cache, mp, sid, chk); rC = run(cc, mpc, sid, chk); rQ = run(cq, mpq, sid, chk)
        cuts, ok, nfull = cuts_of(x, S['post']); assert nfull == len(sid), (nfull, len(sid))
        row = dict(id=i, video=v, grp=QS[i]['grp'], task=QS[i]['task'], gt=x['gt'], nC=nC, ks=[ks[0], ks[-1]], evk=[evk[0], evk[-1]], nsuffix=len(sid),
                   cuts=cuts, cuts_prefix_ok=ok, sec_prefill_video=round(tpre, 1), **{f'lg{n}': R4(r['lg']) for n, r in zip('FCQ', (rF, rC, rQ))})
        if i in REF: row['ref_maxdiff'] = max(abs(a - b) for n in 'FCQ' for a, b in zip(row[f'lg{n}'], REF[i][f'lg{n}']))
        if chk: row['oproj_err'] = max(rF['err'], rC['err'], rQ['err'])
        np.savez(f'{NPZ}/{i}.npz', aoF=rF['ao'].half().numpy(), aoC=rC['ao'].half().numpy(), aoQ=rQ['ao'].half().numpy(), cuts=np.array(cuts))
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
        if args.smoke: print('Q', i, 'L', len(sid), 'ref_maxdiff', row.get('ref_maxdiff'), 'oproj_err', row.get('oproj_err'), 'cuts_ok', ok, 'sec', row['sec_q'], flush=True)
        del rF, rC, rQ, cc, Sc; torch.cuda.empty_cache()
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'questions', len(qs), 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1),
          'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def run_all():
    global vids
    vids = [v for v in vids if any(QALL[i]['video_rel'] == v and i not in DONE and QALL[i]['ev_a'] is not None for i in QS)]
    from concurrent.futures import ThreadPoolExecutor
    EX = ThreadPoolExecutor(1); fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
    for vi, v in enumerate(vids):
        V, Bc = fut.pop(v).result()
        if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
        oom = False
        try: one_video(vi, v, V, Bc)
        except torch.cuda.OutOfMemoryError: oom = True
        if oom:
            import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); print('OOM_SKIP', v, flush=True)
        del V, Bc
print('ovo-76 part', args.part, 'videos', len(vids), 'done before', len(DONE), flush=True)
run_all(); print('ALL_DONE', flush=True)

