"""ovo-148 full-system read = m146f.py with LoRA X = results/r148/L/final.pt."""
"""ovo-146 full-system read = m145f.py with the LoRA X = results/r148/L/final.pt (same T002 projector)."""
"""ovo-145 full-system read = m144f.py verbatim except projector results/r135/returns/T002/stage1/final.pt and default LoRA X = results/r148/L/final.pt.
Original m144f docstring follows."""
"""ovo-144 full-system read = m141.py (ovo-141) with gate 0.2 and the ovo-144 write LoRA (X = results/r148/L/final.pt); everything else verbatim.
Smoke: --loras O=results/r126/L/final.pt on one video, compared with ovo-130 g0.2:O:P:{own,other} and ovo-136 own (argmax level, bitwise count).
Keys g0.2:{tag}:P:{own|other}@o{k}. Original m141 docstring follows.
ovo-141 (2026-11-17): full system with a larger gate on the segment section (0.5 / 1.0 instead of 0.2), no training.
Setup = ovo-140 m140.py / ovo-130 P rows verbatim, except: (a) the section stays in all 6 full-attention layers (as ovo-130 / ovo-136,
not ovo-140's 3 layers); (b) the constant gate of the separate section softmax (m111g.attnG, o = Attn(q; C) + g * Attn(q; S)) takes the
values in --gates; (c) two write LoRAs, --loras tag=path: O = ovo-126 (results/r126/L/final.pt), N = ovo-129 (results/r129/L/final.pt),
projector results/r135/returns/T002/stage1/final.pt for both (as m130.py). Segments written independently from the prompt-prefix state at TPOS[t]
(write_pre, kind 'P'), merged to <= 51 groups (m104lib.groups_for + sec_mean). own = own-video segments; other = next video of qsel51,
segment t <- partner segment floor(t*n_partner/n_own) (cache d['other'] / d['io']). Keys: 'g{gate}:{tag}:P:{own|other}@o{k}' (same format
as ovo-130). No r0 read (taken from ovo-130). Smoke (--smoke 1): gates should include 0.2; checks argmax / bitwise agreement with the
ovo-130 g0.2 rows of the same video. Cache: results/r130/lvb_cache/<v>.pt else results/r136/lvb_cache/<v>.pt. Output <outdir>/<video>.jsonl."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default='results/r148/lvb'); ap.add_argument('--videos', default='')
ap.add_argument('--loras', default='X=results/r148/L/final.pt'); ap.add_argument('--gates', default='0.2'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
vids = [v for v in args.videos.split(',') if v]; assert vids and all(v in VALL for v in vids)
GATES = [float(g) for g in args.gates.split(',')]
PRJ = load_proj100(f'{B}/results/r135/returns/T002/stage1/final.pt'); PRJ.eval(); LSD = {}; WS = {}
for kv in args.loras.split(','):
    w, p_ = kv.split('='); st_ = torch.load(f'{B}/{p_}', map_location='cpu', weights_only=False); LSD[w] = {k: t.float().to(DEV) for k, t in st_['lora'].items()}; WS[w] = dict(lora=p_, step=st_.get('step'), tensors=len(LSD[w]))
def use(w): n = LZ.load(LSD[w]); assert n == 24, n
assert bool((MG.GATE['g'] == 0).all())
print('FULL', FULL, 'gates', GATES, 'write sides B2 +', json.dumps(WS), 'gpu', GPU, flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0):   # m140.write_pre / m130.write_pre verbatim
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
def mk(RAW, G): return sec_mean({li: torch.cat([r[li][0] for r in RAW]) for li in FULL}, {li: torch.cat([r[li][1] for r in RAW]) for li in FULL}, G)
todev = lambda x: x.to(DEV) if torch.is_tensor(x) else x
def cache_from(state):   # m140.cache_from verbatim
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
def vecs(v, u, io=None):   # m140.vecs verbatim
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; nT = len(T30); Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io2 = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]; assert io is None or list(io) == io2
    return torch.from_numpy(z['tile'].astype(np.float32)).to(DEV), torch.from_numpy(Wu[io2]).to(DEV), T30, io2
def cpath(v):
    p = f'{B}/results/r130/lvb_cache/{v}.pt'; return p if os.path.exists(p) else f'{B}/results/r136/lvb_cache/{v}.pt'
gk = lambda g: f'g{g}'
def one(v):
    path = cpath(v); t0 = time.time(); tim = {}; d = torch.load(path, map_location='cpu', weights_only=False); cache = cache_from(d['END']); tim['load'] = round(time.time() - t0, 1); nT = d['nT']; mp = d['mp']; TPOS = d['TPOS']
    z_own, z_oth, T30, io = vecs(v, d['other'], io=d['io']); assert T30 == [tuple(x) for x in d['tiles']] and len(T30) == nT
    G = groups_for(nT); assert G == d['G']; qs = d['qs']; SM = {}
    t1 = time.time(); SEC = {}
    with torch.no_grad():
        SO, SX = PRJ(z_own), PRJ(z_oth)
        for w in WS:
            use(w); SEC[(w, 'own')] = mk([write_pre(SO[t], TPOS[t]) for t in range(nT)], G); SEC[(w, 'other')] = mk([write_pre(SX[t], TPOS[t]) for t in range(nT)], G)
    SM['section_len_per_layer'] = {f'{w}:{s}': {li: int(SEC[(w, s)][0][li][0].shape[2]) for li in FULL} for (w, s) in SEC}; SM['bias_layers'] = {f'{w}:{s}': sorted(SEC[(w, s)][1]) for (w, s) in SEC}
    tim['writes'] = round(time.time() - t1, 1)
    SID = {(i, k): todev(d['sid'][f'{i}@o{k}']) for i in qs for k in range(4)}; LG = {i: {} for i in qs}; t1 = time.time()
    with torch.no_grad():
        for g in GATES:
            MG.GATE['g'].data.fill_(g)
            try:
                for i in qs:
                    for k in range(4):
                        for (w, s) in SEC: LG[i][f'{gk(g)}:{w}:P:{s}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[(w, s)])
            finally: MG.GATE['g'].data.zero_()
    tim['reads'] = round(time.time() - t1, 1)
    if 0.2 in GATES:   # smoke check against ovo-130 (cross-job: argmax level; bitwise count reported)
        o130 = {x['id']: x for x in map(json.loads, open(f'{B}/results/r130/lvb/{v}.jsonl')) if x.get('kind') == 'q'}
        o136 = {x['id']: x for x in map(json.loads, open(f'{B}/results/r136/lvb/{v}.jsonl')) if x.get('kind') == 'q'} if os.path.exists(f'{B}/results/r136/lvb/{v}.jsonl') else {}
        for (w, s) in SEC:
            if w == 'O' and s == 'own' and o136:
                SM['g0.2_O_own_argmax_equal_ovo136_own'] = f"{sum(int(np.argmax(LG[i][f'g0.2:O:P:own@o{k}']) == np.argmax(o136[i]['lg'][f'own@o{k}'])) for i in qs for k in range(4))}/{4 * len(qs)}"
                SM['g0.2_O_own_bitwise_equal_ovo136_own'] = f"{sum(int(LG[i][f'g0.2:O:P:own@o{k}'] == o136[i]['lg'][f'own@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
            a, b = f'g0.2:{w}:P:{s}', f'g0.2:{w}:P:{s}'
            if b + '@o0' not in o130[next(iter(qs))]['lg']: continue
            SM[f'g0.2_{w}_{s}_argmax_equal_ovo130'] = f"{sum(int(np.argmax(LG[i][a + f'@o{k}']) == np.argmax(o130[i]['lg'][b + f'@o{k}'])) for i in qs for k in range(4))}/{4 * len(qs)}"
            SM[f'g0.2_{w}_{s}_bitwise_equal_ovo130'] = f"{sum(int(LG[i][a + f'@o{k}'] == o130[i]['lg'][b + f'@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
            SM[f'g0.2_{w}_{s}_maxdiff_ovo130'] = max(max(abs(x - y) for x, y in zip(LG[i][a + f'@o{k}'], o130[i]['lg'][b + f'@o{k}'])) for i in qs for k in range(4))
    print('CHECK', v, json.dumps(SM), flush=True)
    rows = [dict(kind='q', id=i, video=v, task=d['meta'][i]['task'], gt=d['meta'][i]['gt'], ev_groups=d['meta'][i]['ev_groups'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', cache=path, video=v, other=d['other'], nC=d['nC'], nT=nT, G=len(G), sec=tim, checks=SM, gates=GATES, write_sides=WS,
                cache_job=d['job'], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'q', len(qs), 'sec', tim, 'right_o0', {f'{gk(g)}:{w}:{s}': sum(int(np.argmax(r['lg'][f'{gk(g)}:{w}:P:{s}@o0'])) == r['gt'] for r in rows) for g in GATES for (w, s) in SEC}, flush=True)
    del cache, SEC, d; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    one(v)
print('ALL_DONE144F', flush=True); sys.stdout.flush(); os._exit(0)
