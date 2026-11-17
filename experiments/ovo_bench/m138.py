"""ovo-138 (2026-11-17, supplement to ovo-137, no training): where the question's queries look inside the segment section in the full
system's 'own' read of ovo-136 (write side B = ovo-125 B2 projector + ovo-126 K/V LoRA, each segment written from the prompt-prefix state at
TPOS[t], merged to <= 51 groups, separate softmax over the section x gate 0.2, cached question-time state results/r130|r136/lvb_cache),
original option order. m111g.attnG is re-executed with its probe line changed to keep the separate-softmax probabilities of EVERY suffix
query (Hq, nq, n_section); the output path is untouched. Per question, layer, query head the group mass (sum of each group's 10 entries)
for 5 readings: last (answer position), all (mean over all suffix queries), q (question tokens), o (option tokens), qo (question+option).
Token classes from the tokenizer's offset mapping of the same suffix string (asserted equal to the cached sid). write_pre / mk / cache_from /
vecs copied verbatim from m136.py. Check: own logits vs ovo-136 own@o0 (bitwise and argmax); probe sums = 1.
--videos v1,v2 -> results/r138/lvb/<video>.npz + .json"""
import os, sys, json, time, argparse, inspect
ap = argparse.ArgumentParser(); ap.add_argument('--videos', default=''); ap.add_argument('--lora', default='results/r126/L/final.pt'); ap.add_argument('--outdir', default='results/r138/lvb')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
_src = inspect.getsource(MG.attnG); _old = "GATE['probe'][li] = p[:, :, -1].detach().float().reshape(Hq, nb).cpu()"; assert _old in _src
exec(_src.replace(_old, "GATE['probe'][li] = p.detach().float().reshape(Hq, nq, nb)"), MG.__dict__)
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = MG.attnG
TL = f'{B}/results/r101/r83v/v'; GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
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
INSTR_ = "\nAnswer with the option's letter from the given choices directly."
def tok_classes(x, sid):
    """0 = question text, 1 = options text, 2 = other (leading newline, instruction, chat template); by each token's start offset."""
    qt = qtext(x); s = '\n' + qt + INSTR_ + post_q; enc = proc.tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
    assert enc['input_ids'] == sid.tolist(), 'suffix mismatch'
    qa, qb, ob = 1, 1 + len(x['question']), 1 + len(qt); cl = []
    for a, b in enc['offset_mapping']:
        cl.append(0 if (a < qb and b > qa) else (1 if qb <= a < ob else 2))
    return np.array(cl)
RDS = ('last', 'all', 'q', 'o', 'qo')
for v in [v for v in args.videos.split(',') if v]:
    if os.path.exists(f'{OD}/{v}.json'): continue
    t0 = time.time(); path = f'{B}/results/r130/lvb_cache/{v}.pt'
    if not os.path.exists(path): path = f'{B}/results/r136/lvb_cache/{v}.pt'
    d = torch.load(path, map_location='cpu', weights_only=False); cache = cache_from(d['END']); nT = d['nT']; mp = d['mp']; TPOS = d['TPOS']
    z_own, _, T30, io = vecs(v, d['other'], io=d['io']); G = groups_for(nT); assert G == d['G']; nG = len(G)
    o136 = {x['id']: x for x in map(json.loads, open(f'{B}/results/r136/lvb/{v}.jsonl')) if x.get('kind') == 'q'}
    with torch.no_grad():
        SO = PRJ(z_own); SEC = mk([write_pre(SO[t], TPOS[t]) for t in range(nT)], G)
        qs = d['qs']; PM = np.zeros((len(qs), len(RDS), len(FULL), 8, nG), np.float32); META = {}; psum = 0.0
        for qi, i in enumerate(qs):
            x = QALL[i]; sid = d['sid'][f'{i}@o0'].to(DEV); cl = tok_classes(x, d['sid'][f'{i}@o0']); MG.GATE['g'].data.fill_(GV); MG.GATE['probe'] = {}
            try: own = rd(cache, mp, sid, *SEC)
            finally: MG.GATE['g'].data.zero_(); PR = MG.GATE['probe']; MG.GATE['probe'] = None
            sel = {'last': [len(cl) - 1], 'all': list(range(len(cl))), 'q': list(np.where(cl == 0)[0]), 'o': list(np.where(cl == 1)[0]), 'qo': list(np.where(cl < 2)[0])}
            for j, li in enumerate(FULL):
                p = PR[li]; assert p.shape[1] == len(cl), (p.shape, len(cl)); psum = max(psum, float((p.sum(-1) - 1).abs().max()))
                g = p.view(p.shape[0], p.shape[1], nG, GWS).sum(-1)
                for r, nm in enumerate(RDS): PM[qi, r, j] = g[:, sel[nm]].mean(1).cpu().numpy()
            META[str(i)] = dict(task=x['task'], gt=x['gt'], ev_a=x['ev_a'], ev_b=x['ev_b'], ev_groups=d['meta'][i]['ev_groups'], own=own, own_ovo136=o136[i]['lg']['own@o0'],
                                n_tok=[int((cl == k).sum()) for k in range(3)], qtok=proc.tokenizer.decode(d['sid'][f'{i}@o0'][np.where(cl == 0)[0]].tolist())[:80])
            del PR
    ch = dict(own_equal_ovo136=f"{sum(int(META[str(i)]['own'] == META[str(i)]['own_ovo136']) for i in qs)}/{len(qs)}",
              own_argmax_equal_ovo136=f"{sum(int(np.argmax(META[str(i)]['own']) == np.argmax(META[str(i)]['own_ovo136'])) for i in qs)}/{len(qs)}", probe_sum_maxerr=psum)
    np.savez_compressed(f'{OD}/{v}.tmp.npz', PM=PM); os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    json.dump(dict(video=v, nC=d['nC'], nG=nG, G=G, tiles=T30, qs=qs, reads=RDS, layers=list(FULL), q=META, checks=ch, cache=path, gpu=GPU, job=JOB, total=round(time.time() - t0, 1)), open(f'{OD}/{v}.json', 'w'))
    print('CHECK', v, json.dumps(ch), 'q0 tokens', META[str(qs[0])]['n_tok'], repr(META[str(qs[0])]['qtok']), 'sec', round(time.time() - t0, 1), flush=True)
    del cache, SEC, d; torch.cuda.empty_cache()
print('ALL_DONE138', flush=True); sys.stdout.flush(); os._exit(0)
