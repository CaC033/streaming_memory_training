
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('--samples', default='data/splice_test.json'); ap.add_argument('--out'); ap.add_argument('--ckpt', default='')
ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=30); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--black_evidence', action='store_true'); ap.add_argument('--dists', default='0,30,60,120,240,480'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc import *
writer = None
if args.ckpt:
    st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
    writer = (Writer(m=a.get('m', 16), K=a.get('K', 16)) if a.get('route', 'v1') == 'v1' else Writer2(m=a.get('m', 16), K=a.get('K', 16), route=a['route'])).to(DEV); print('load', writer.load_state_dict(st['writer']), 'trained samples', st['step'], flush=True); writer.eval()
W = args.window; DISTS = [int(x) for x in args.dists.split(',')]; CH = 16
PS = [int(x) for x in args.parts.split(',')]
ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set()
if os.path.exists(args.out): done = {json.loads(l)['qid'] for l in open(args.out)}
fo = open(args.out, 'a')
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s, args.black_evidence)); nC = len(S['spans']); q = s['question']
    ev_end_t = S['ev'][1]; ev_last = S['ev_chunks'][-1]; asks = {}
    for d in DISTS:
        k = max(ev_last, math.ceil((ev_end_t + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], n_chunks=nC, ev_chunks=S['ev_chunks'], res={}); stats = []
    def on_chunk(k, cache, cA, bank, mem, win):
        for d in asks.get(k, []):
            mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
            with torch.no_grad():
                r['full'] = answer(S, copy.deepcopy(cA), mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                c1 = copy.deepcopy(cache); set_mem(c1, mem)
                r[f'win{W}_mem'] = answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r[f'win{W}_memclear'] = answer(S, copy.deepcopy(cache), mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                cC = fwd(S, 0, S['P'], None)
                for kk, _n in win: cC = fwd(S, *S['spans'][kk], cC, [kk])
                r[f'win{W}_reset'] = answer(S, cC, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
            r[f'win{W}_ev_in'] = int(all(e in {kk for kk, _ in win} for e in S['ev_chunks']))
            r['items'] = len(bank['items']); r['n_mem_tokens'] = 0 if mem is None else int(mem[0][0].shape[2])
    with torch.no_grad():
        stream(S, writer, W, on_chunk=on_chunk, stats=stats, full=True)
    rec['writes'] = dict(merge=stats.count('merge'), new=stats.count('new'), replace=stats.count('replace'), skip=stats.count('skip'))
    rec['sec'] = round(time.time() - t0, 1); rec['mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    fo.write(json.dumps(rec) + '\n'); fo.flush(); torch.cuda.empty_cache()
    print(s['qid'], 'chunks', nC, 'sec', rec['sec'], 'writes', rec['writes'], flush=True)
