"""ovo-137 example figures, segment half (lead 2026-11-17): for a few questions, the full system's 'own' read of ovo-136 (write side B =
ovo-125 B2 projector + ovo-126 K/V LoRA, each segment written from the prompt-prefix state at TPOS[t], merged to <= 51 groups, separate
softmax over the section x gate 0.2, cached question-time state results/r130|r136/lvb_cache) with m111g's probe on: the separate-softmax
probabilities of the answer-position query over the section entries, per full-attention layer and query head. Functions copied verbatim
from m136.py (write_pre, mk, vecs, cache_from). Check: own logits vs ovo-136 own@o0.
--qs video:id,video:id,...  -> results/r137/fig/seg_<id>.json"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--qs', default=''); ap.add_argument('--lora', default='results/r126/L/final.pt')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); OD = f'{B}/results/r137/fig'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']
PRJ = load_proj100(f'{B}/results/r125/B2/final.pt'); PRJ.eval(); st_ = torch.load(f'{B}/{args.lora}', map_location='cpu', weights_only=False); LSD = {k: t.float().to(DEV) for k, t in st_['lora'].items()}
n_ = LZ.load(LSD); assert n_ == 24, n_
assert bool((MG.GATE['g'] == 0).all()); GV = 0.2
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=lscore)[0]]
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0, lora=True):
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    if lora:
        with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    else: lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
def mk(RAW, G): return sec_mean({li: torch.cat([r[li][0] for r in RAW]) for li in FULL}, {li: torch.cat([r[li][1] for r in RAW]) for li in FULL}, G)
def cache_from(state):
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
def vecs(v, u, io=None):
    z = np.load(f'{TL}/{v}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; nT = len(T30); Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io2 = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]; assert io is None or list(io) == io2
    return torch.from_numpy(z['tile'].astype(np.float32)).to(DEV), torch.from_numpy(Wu[io2]).to(DEV), T30, io2
BYV = {}
for x in args.qs.split(','): v, i = x.split(':'); BYV.setdefault(v, []).append(int(i))
for v, ids in BYV.items():
    t0 = time.time(); path = f'{B}/results/r130/lvb_cache/{v}.pt'
    if not os.path.exists(path): path = f'{B}/results/r136/lvb_cache/{v}.pt'
    d = torch.load(path, map_location='cpu', weights_only=False); cache = cache_from(d['END']); nT = d['nT']; mp = d['mp']; TPOS = d['TPOS']
    z_own, _, T30, io = vecs(v, d['other'], io=d['io']); G = groups_for(nT); assert G == d['G']
    with torch.no_grad():
        SO = PRJ(z_own); SEC = mk([write_pre(SO[t], TPOS[t]) for t in range(nT)], G)
        o136 = {x['id']: x for x in map(json.loads, open(f'{B}/results/r136/lvb/{v}.jsonl')) if x.get('kind') == 'q'}
        for i in ids:
            sid = d['sid'][f'{i}@o0'].to(DEV); r0 = rd(cache, mp, sid); MG.GATE['g'].data.fill_(GV); MG.GATE['probe'] = {}
            try: own = rd(cache, mp, sid, *SEC)
            finally: MG.GATE['g'].data.zero_(); PR = MG.GATE['probe']; MG.GATE['probe'] = None
            gm = {str(li): PR[li].view(PR[li].shape[0], len(G), GWS).sum(-1).tolist() for li in FULL}   # (Hq, nG) mass per group
            out = dict(video=v, id=i, task=QALL[i]['task'], gt=QALL[i]['gt'], ev_a=QALL[i]['ev_a'], ev_b=QALL[i]['ev_b'], ev_groups=d['meta'][i]['ev_groups'], G=G, tiles=T30,
                       group_mid_sec=[(T30[mem[0]][0] + T30[mem[-1]][1]) / 2 for mem in G], group_span_sec=[[T30[mem[0]][0], T30[mem[-1]][1]] for mem in G],
                       group_mass=gm, own=own, r0_cached=r0, own_ovo136=o136[i]['lg']['own@o0'], r0_ovo136=o136[i]['lg']['r0@o0'],
                       own_equal_ovo136=own == o136[i]['lg']['own@o0'], own_argmax_equal_ovo136=bool(np.argmax(own) == np.argmax(o136[i]['lg']['own@o0'])), gate=GV, gpu=GPU, job=JOB, cache=path)
            json.dump(out, open(f'{OD}/seg_{i}.json', 'w')); print('Q', v, i, 'own', own, 'ovo136', o136[i]['lg']['own@o0'], 'equal', out['own_equal_ovo136'], flush=True)
    del cache, SEC, d; torch.cuda.empty_cache(); print(v, 'sec', round(time.time() - t0, 1), flush=True)
print('ALL_DONE137F', flush=True); sys.stdout.flush(); os._exit(0)
