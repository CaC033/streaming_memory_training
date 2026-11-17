"""ovo-140 (2026-11-17): full system with the segment section given only to the detail-store layers (3/7/11), no training.
Setup = ovo-136 own/other reads verbatim (m136.py): write side B (ovo-125 B2 projector results/r125/B2/final.pt + ovo-126 K/V LoRA
results/r126/L/final.pt), every segment written independently from the prompt-prefix state at TPOS[t] (m130b write_pre, kind 'P'), merged to
<= 51 groups (m104lib.groups_for + sec_mean), separate softmax over the section x fixed gate 0.2 (m111g.attnG). Only change: the section K/V is
appended (and its zero bias set) in layers 3/7/11 only; layers 15/19/23 get a zero-length section and no bias, so attnG takes the plain path
(output = detail store alone in those layers).
Reads per question x 4 cyclic option orders: r0 (detail store alone), own3 (own-video segments, 3 layers), other3 (partner = next video in
qsel51, segment t <- partner segment floor(t*n_partner/n_own), cache d['other'] / d['io'], 3 layers). --smoke N also reads own6 (section in
all 6 layers = ovo-136 own) for the first N questions and logs, per attention call, the layer, key length and section length actually seen.
Cache: results/r130/lvb_cache/<v>.pt if present else results/r136/lvb_cache/<v>.pt. Output <outdir>/<video>.jsonl (resume)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default='results/r140/lvb'); ap.add_argument('--videos', default='')
ap.add_argument('--lora', default='results/r126/L/final.pt'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
vids = [v for v in args.videos.split(',') if v]; assert vids and all(v in VALL for v in vids)
PRJ = load_proj100(f'{B}/results/r125/B2/final.pt'); PRJ.eval(); st_ = torch.load(f'{B}/{args.lora}', map_location='cpu', weights_only=False); LSD = {k: t.float().to(DEV) for k, t in st_['lora'].items()}
n_ = LZ.load(LSD); assert n_ == 24, n_
assert bool((MG.GATE['g'] == 0).all()); GV = 0.2; L3 = [3, 7, 11]; assert all(li in FULL for li in L3), FULL
print('FULL', FULL, 'section layers', L3, 'write side B2 +', args.lora, 'lora step', st_.get('step'), 'gpu', GPU, flush=True)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0):   # m136.write_pre (lora=True) verbatim
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
def mk(RAW, G): return sec_mean({li: torch.cat([r[li][0] for r in RAW]) for li in FULL}, {li: torch.cat([r[li][1] for r in RAW]) for li in FULL}, G)
def only(sec, layers):   # the one change: section K/V and bias kept only in `layers`; other layers zero-length section, no bias
    E, BZ = sec; return ({li: (E[li][0], E[li][1]) if li in layers else (E[li][0][:, :, :0], E[li][1][:, :, :0]) for li in FULL}, {li: BZ[li] for li in layers})
todev = lambda x: x.to(DEV) if torch.is_tensor(x) else x
def cache_from(state):   # m136.cache_from verbatim
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
def vecs(v, u, io=None):   # m136.vecs verbatim
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; nT = len(T30); Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io2 = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]; assert io is None or list(io) == io2
    return torch.from_numpy(z['tile'].astype(np.float32)).to(DEV), torch.from_numpy(Wu[io2]).to(DEV), T30, io2
LOG = {'on': False, 'calls': []}
_aG = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]; assert _aG is MG.attnG
def attn_log(module, query, key, value, attention_mask, **kw):
    if LOG['on'] and _m9.TRN['on'] and getattr(module, 'layer_idx', None) in FULL:
        bz = _m9.TRN['bias'].get(module.layer_idx); LOG['calls'].append((module.layer_idx, int(key.shape[2]), 0 if bz is None else int(bz.shape[0])))
    return _aG(module, query, key, value, attention_mask, **kw)
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_log
def cpath(v):
    p = f'{B}/results/r130/lvb_cache/{v}.pt'; return p if os.path.exists(p) else f'{B}/results/r136/lvb_cache/{v}.pt'
def one(v):
    path = cpath(v); t0 = time.time(); tim = {}; d = torch.load(path, map_location='cpu', weights_only=False); cache = cache_from(d['END']); tim['load'] = round(time.time() - t0, 1); nT = d['nT']; mp = d['mp']; TPOS = d['TPOS']
    z_own, z_oth, T30, io = vecs(v, d['other'], io=d['io']); assert T30 == [tuple(x) for x in d['tiles']] and len(T30) == nT
    G = groups_for(nT); assert G == d['G']; qs = d['qs'][:args.smoke] if args.smoke else d['qs']; SM = {'detail_store_entries_per_layer': {li: d['lay'][j]['old'] for j, li in enumerate(FULL)}}
    t1 = time.time()
    with torch.no_grad():
        SO, SX = PRJ(z_own), PRJ(z_oth); S6 = {'own': mk([write_pre(SO[t], TPOS[t]) for t in range(nT)], G), 'other': mk([write_pre(SX[t], TPOS[t]) for t in range(nT)], G)}
        SEC = {'own3': only(S6['own'], L3), 'other3': only(S6['other'], L3)}
        if args.smoke: SEC['own6'] = S6['own']
        SM['section_len_per_layer'] = {nm: {li: int(SEC[nm][0][li][0].shape[2]) for li in FULL} for nm in SEC}; SM['bias_layers'] = {nm: sorted(SEC[nm][1]) for nm in SEC}
    tim['writes'] = round(time.time() - t1, 1)
    SID = {(i, k): todev(d['sid'][f'{i}@o{k}']) for i in qs for k in range(4)}; LG = {i: {} for i in qs}; t1 = time.time()
    with torch.no_grad():
        for i in qs:
            for k in range(4):
                LG[i][f'r0@o{k}'] = rd(cache, mp, SID[(i, k)]); MG.GATE['g'].data.fill_(GV)
                try:
                    for nm in SEC:
                        if args.smoke and i == qs[0] and k == 0: LOG['on'] = True; LOG['calls'] = []
                        LG[i][f'{nm}@o{k}'] = rd(cache, mp, SID[(i, k)], *SEC[nm])
                        if LOG['on']: SM[f'attn_calls_{nm}'] = [list(x) for x in LOG['calls']]; LOG['on'] = False
                finally: MG.GATE['g'].data.zero_()
    tim['reads'] = round(time.time() - t1, 1)
    f130 = f'{B}/results/r130/lvb/{v}.jsonl'; f136 = f'{B}/results/r136/lvb/{v}.jsonl'
    o130 = {x['id']: x for x in map(json.loads, open(f130)) if x.get('kind') == 'q'}; o136 = {x['id']: x for x in map(json.loads, open(f136)) if x.get('kind') == 'q'}
    SM['r0_equal_ovo136'] = f"{sum(int(LG[i][f'r0@o{k}'] == o136[i]['lg'][f'r0@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
    SM['r0_equal_cache_ref'] = f"{sum(int(LG[i][f'r0@o{k}'] == d['ref'][i][f'r0@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
    if args.smoke:
        SM['own6_equal_ovo136_own'] = f"{sum(int(LG[i][f'own6@o{k}'] == o136[i]['lg'][f'own@o{k}']) for i in qs for k in range(4))}/{4 * len(qs)}"
        SM['own6_argmax_equal_ovo136_own'] = f"{sum(int(np.argmax(LG[i][f'own6@o{k}']) == np.argmax(o136[i]['lg'][f'own@o{k}'])) for i in qs for k in range(4))}/{4 * len(qs)}"
        SM['own6_maxdiff_ovo136_own'] = max(max(abs(a - b) for a, b in zip(LG[i][f'own6@o{k}'], o136[i]['lg'][f'own@o{k}'])) for i in qs for k in range(4))
        SM['own3_differs_from_own6'] = sum(int(LG[i][f'own3@o{k}'] != LG[i][f'own6@o{k}']) for i in qs for k in range(4)); SM['own3_differs_from_r0'] = sum(int(LG[i][f'own3@o{k}'] != LG[i][f'r0@o{k}']) for i in qs for k in range(4))
    print('CHECK', v, json.dumps(SM), flush=True)
    rows = [dict(kind='q', id=i, video=v, task=d['meta'][i]['task'], gt=d['meta'][i]['gt'], ev_groups=d['meta'][i]['ev_groups'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', cache=path, video=v, other=d['other'], nC=d['nC'], nT=nT, G=len(G), sec=tim, checks={k_: v_ for k_, v_ in SM.items() if not k_.startswith('attn_calls')}, gate=GV, section_layers=L3,
                cache_job=d['job'], gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'q', len(qs), 'sec', tim, 'right_o0', {nm: sum(int(np.argmax(r['lg'][nm + '@o0'])) == r['gt'] for r in rows) for nm in ['r0'] + list(SEC)}, flush=True)
    del cache, SEC, S6, d; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    one(v)
print('ALL_DONE140', flush=True); sys.stdout.flush(); os._exit(0)
