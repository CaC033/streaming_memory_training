"""ovo-100 (Qwen3.5-2B via MEMC_MODEL; m99c.py with stream100 and two base layouts perhead / b1 per budget). ovo-99 stage 1 / teacher cache (frozen Qwen) on results/r99/data.json streams (the longest long_train streams, ~55 min).
Teacher = full KV (all tokens, block prefill 48 chunks), as ovo-90: per question 5 letter scores + 8 full-attention layer outputs at every
answer-suffix token (fp16) -> results/r99/cache/<stream>_teach.pt. Bounded = B1 stream (ovo-70; old store in layers 3/7/11/15) with the
detail budget(s) given by --budgets, no segment section, question at the stream end: letters, hidden distance and KL to the teacher.
One json per stream (results/r99/cache/<stream>.json)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--split', default='heldout'); ap.add_argument('--budgets', default='8192'); ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--outdir', default='results/r100/cache'); ap.add_argument('--confs', default='perhead:b1'); ap.add_argument('--tag', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
DATA = json.load(open(f'{B}/results/r99/data.json'))   # same streams as ovo-99
CONF = {'perhead': [1] * NL, 'b1': [2] * (NL // 2) + [0] * (NL - NL // 2)}; CN = [x for x in args.confs.split(':') if x]; OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
BUD = [int(x) for x in args.budgets.replace(':', ',').split(',') if x and int(x) > 0]   # --budgets 0: teacher only   # ':' separator (sbatch --export splits on ',')
todo = [o for o in DATA if o['split'] == args.split]
todo = todo[:1] if args.smoke else todo[args.part::args.nparts]
JS = lambda o: f"{OD}/{o['stream']}{args.tag}.json"
todo = [o for o in todo if not os.path.exists(JS(o))]
@torch.no_grad()
def teacher(S, VCc, o, mp):
    cache = full_encode(S, VCc); out = []
    for q in o['questions']:
        sid = sid5(q); lg, H = qpass(cache, mp, sid)
        out.append(dict(sid=sid.cpu(), H=H.half().cpu(), lg=lg.cpu(), gt=q['gt']))
    del cache; torch.cuda.empty_cache(); return out
def one(o, pairs):
    t0 = time.time(); tim = {}; Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == o['nC']; P = S['P']
    mp = maxpos(S, nC - 1); t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    TP = f"{OD}/{o['stream']}_teach.pt"
    if os.path.exists(TP): T = torch.load(TP)
    else:
        t1 = time.time(); T = teacher(S, VCc, o, mp); tim['teacher'] = round(time.time() - t1, 1); torch.save(T, TP + '.tmp'); os.replace(TP + '.tmp', TP)
    res = dict(teacher=[[round(float(x), 4) for x in t['lg']] for t in T])
    seed = int(o['stream'])
    for bud, cn in [(b_, c_) for b_ in BUD for c_ in CN]:
        nsched = [min(bud, S['spans'][k][1]) for k in range(nC)]
        t1 = time.time(); cache, lay, st = stream100(S, seed, VCc, nsched, [0] * nC, facl=CONF[cn]); tim[f'stream_{cn}_{bud}'] = round(time.time() - t1, 1)
        L, HD, KL = [], [], []
        with torch.no_grad():
            for q, t in zip(o['questions'], T):
                lg, H = qpass(cache, mp, sid5(q)); L.append([round(float(x), 4) for x in lg]); HD.append(round(float(hid_dist(H, t['H'].to(DEV))), 5)); KL.append(round(float(kl5(lg, t['lg'].to(DEV))), 5))
        res[f'{cn}_b{bud}'] = dict(lg=L, hd=HD, kl=KL, lay=lay, budget=st); del cache; torch.cuda.empty_cache()
    info = dict(stream=o['stream'], split=o['split'], nC=nC, P=P, mp=mp, sec=tim, total=round(time.time() - t0, 1), gt=[q['gt'] for q in o['questions']],
                role=[q['role'] for q in o['questions']], type=[q['type'] for q in o['questions']], dist_end=[q['dist_end'] for q in o['questions']],
                res=res, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0))
    json.dump(info, open(JS(o) + '.tmp', 'w')); os.replace(JS(o) + '.tmp', JS(o))
    tr = sum(int(np.argmax(x)) == g for x, g in zip(res['teacher'], info['gt'])); br = {k: sum(int(np.argmax(x)) == g for x, g in zip(v['lg'], info['gt'])) for k, v in res.items() if k != 'teacher'}
    print(o['stream'], 'nC', nC, 'sec', tim, 'total', info['total'], 'GB', info['gb_peak'], 'teacher right', tr, 'bounded right', br, flush=True)
    del S, VCc, T; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'streams', [o['stream'] for o in todo], flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode_stream, todo[0])} if todo else {}
for j, o in enumerate(todo):
    t1 = time.time(); pairs = fut.pop(j).result(); print(o['stream'], 'decode wait', round(time.time() - t1, 1), flush=True)
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode_stream, todo[j + 1])
    one(o, pairs); del pairs
print('ALL_DONE', flush=True)
