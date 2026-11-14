"""ovo-116 validation (2026-11-14). 20 validation streams on the results/r111/valcache snapshots, reads as m111t.py / m112.py / m113v.py.
Checkpoints read in the same job, on the same card, for every stream: A25 / A50 / B25 / B50 = results/r116/train/arm{A,B}/val_step{25,50}.pt
(projector = results/r104/warm/final.pt loaded with load_proj100, eval; LoRA + gates from the checkpoint), and R50 = ovo-111
results/r111/train/val_step50.pt (its own projector, LoRA, gates; 2K kept, original order, own / other only).
Per question (key '<ckpt>:<cond prefix><read>[@o<k>]_<bud>'; 'none' keys have no ckpt prefix: the read without a section does not depend
on the checkpoint): 2K kept / 2K evidence span deleted / 8K kept x own / other / mean (mean = per-position mean over groups of K and V,
as the ovo-111 diagnosis); 2K detail store masked: masked_none, <ckpt>:masked_own / masked_other. At step 50 (A50, B50) also the cyclic
option orders mcq(x, k), k = 1..n-1, for none / own / other / mean under all three conditions. Attention probe (m111g GATE['probe']) of the
own read, 2K kept, last prompt token: per layer and query head the evidence-group share, its best rank and the normalised entropy (as the
ovo-111 diagnosis). Smoke on the first stream of each job: arm checkpoints' projector tensors = final.pt, arm A's LoRA B = 0, the projector
output = load_proj100(final.pt) bitwise."""
import os, sys, json, time, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--out', default='results/r116/val'); ap.add_argument('--pad', type=float, default=1.0)
ap.add_argument('--train', default='results/r116/train'); ap.add_argument('--steps', default='25,50'); ap.add_argument('--limit_q', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
LZ.install(lm, FULL, 16, 16.0); LZ.patch_writes(_m6)
GPU = torch.cuda.get_device_name(0); VC = f'{B}/results/r111/valcache'; OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
FIN = f'{B}/results/r104/warm/final.pt'; FINAL = torch.load(FIN, map_location='cpu', weights_only=False)
projF = load_proj100(FIN); projF.eval()
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return torch.from_numpy(np.concatenate([tiles(pc) for pc in s['pieces']])).to(DEV)
def by_prop(Wp, nT): return Wp[torch.clamp((torch.arange(nT, device=DEV).float() * len(Wp) / nT).floor().long(), max=len(Wp) - 1)]
def mcq(x, k=0): n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
rnd = lambda t: [round(float(a), 4) for a in t]
def load_vc(path, s):
    d = torch.load(path, map_location='cpu', weights_only=False); d['cache'] = cache_from(d.pop('END')); d['s'] = s; d['starts'] = d['starts'].to(DEV)
    d['lay'] = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in L_.items()} for L_ in d['lay']]; return d
def hm_of(R1, q): a, b = MG.ev_window(R1['s'], q, QF, args.pad); return MG.make_hm(R1['cache'], R1['lay'], R1['starts'], a, b)
STEPS = [int(x) for x in args.steps.split('+')] if '+' in args.steps else [int(x) for x in args.steps.split(',')]
CK = [(f'{X}{st}', f'{B}/{args.train}/arm{X}/val_step{st}.pt') for st in STEPS for X in ('A', 'B')] + [('R50', f'{B}/results/r111/train/val_step50.pt')]
CKD = {}
for nm, path in CK:
    ck = torch.load(path, map_location='cpu', weights_only=False); lsd = {k: v for k, v in ck.items() if k.startswith('lora.')}; gsd = {k: v for k, v in ck.items() if k.startswith('gate.')}
    if nm == 'R50':
        pr = Proj100(float(ck['VIS_RMS'])).to(DEV); pr.load_state_dict({k: v.float() for k, v in ck.items() if not (k.startswith('lora.') or k.startswith('gate.') or k == 'VIS_RMS')}); pr.eval()
    else: pr = projF
    CKD[nm] = dict(path=path, lora=lsd, gate=gsd, proj=pr, raw=ck)
def use_ck(nm): LZ.load(CKD[nm]['lora']); MG.gate_load(CKD[nm]['gate'])
VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']
nq_ = {t: len([q for q in BYV[t]['qs'] if q['fmt'] == 'mc']) for t in PK}; load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for t in sorted(PK, key=lambda t: (-nq_[t], t)): j = int(np.argmin(load_)); assign[j].append(t); load_[j] += nq_[t]
todo = assign[args.part]; print('ckpts', [c for c, _ in CK], 'gpu', GPU, 'streams', todo, flush=True)
CONDS = [(2048, ''), (2048, 'del_'), (8192, '')]; ORD = [f'{X}{STEPS[-1]}' for X in ('A', 'B')]
CH = dict(gpu=GPU); FIRST = [True]
def rd(cache, mp, x, SE=None): return rnd(qa_read(cache, mp, x, *SE)[1]) if SE is not None else rnd(qa_read(cache, mp, x)[1])
@torch.no_grad()
def run_stream(R1, s, LG, AT):
    bud = R1['bud']; cache = R1['cache']; nT = R1['nT']; qs = [q for q in s['qs'] if q['fmt'] == 'mc']
    if args.limit_q: qs = qs[:args.limit_q]
    Wo = W_of(s); Wx = by_prop(W_of(BYV[s['partner']]), nT)
    if FIRST[0]:
        ref = load_proj100(FIN); ref.eval(); CH['proj_output_bitwise'] = bool(torch.equal(projF(Wo), ref(Wo))); del ref
        CH['ckpt_proj_equals_final'] = {nm: all(torch.equal(CKD[nm]['raw'][k], FINAL[k]) for k in FINAL if k != 'VIS_RMS') for nm in CKD if nm != 'R50'}
        CH['armA_lora_B_zero'] = {nm: all(bool((v == 0).all()) for k, v in CKD[nm]['lora'].items() if k.endswith('.B')) for nm in CKD if nm.startswith('A')}
        CH['pass'] = CH['proj_output_bitwise'] and all(CH['ckpt_proj_equals_final'].values()) and all(CH['armA_lora_B_zero'].values()); print('CHECK', json.dumps(CH), flush=True)
        if not CH['pass']: sys.exit(3)
        FIRST[0] = False
    mean = lambda K: K.float().mean(0, keepdim=True).to(K.dtype).expand_as(K).contiguous()
    SEC = {}
    for nm in CKD:
        if nm == 'R50' and bud != 2048: continue
        use_ck(nm); pr = CKD[nm]['proj']; Ko, Vo, G = section_of(R1, pr(Wo)); Kx, Vx, _ = section_of(R1, pr(Wx)); assert len(G) == nT
        SEC[nm] = {'own': sec_mean(Ko, Vo, G), 'other': sec_mean(Kx, Vx, G)}
        if nm != 'R50': SEC[nm]['mean'] = sec_mean({li: mean(Ko[li]) for li in FULL}, {li: mean(Vo[li]) for li in FULL}, G)
    for b_, pre in CONDS:
        if b_ != bud: continue
        for q in qs:
            x0 = QF[q['id']]; n = len(x0['options']); x = mcq(x0); hm = hm_of(R1, q)[0] if pre == 'del_' else None; L_ = LG[q['id']]; ev = sorted(set(q['ev_segs']))
            with MG.deletion(hm):
                L_[f'{pre}none_{bud}'] = rd(cache, R1['mp'], x)
                for kk in range(1, n): L_[f'{pre}none@o{kk}_{bud}'] = rd(cache, R1['mp'], mcq(x0, kk))
                for nm in SEC:
                    if nm == 'R50' and pre != '': continue
                    use_ck(nm)
                    for k, SE in SEC[nm].items():
                        probe = (pre == '' and bud == 2048 and k == 'own')
                        if probe: MG.GATE['probe'] = {}
                        L_[f'{nm}:{pre}{k}_{bud}'] = rd(cache, R1['mp'], x, SE)
                        if probe:
                            pr_ = MG.GATE['probe']; MG.GATE['probe'] = None; a_ = {}
                            for li in FULL:
                                g_ = pr_[li].reshape(MG.HQ, nT, GWS).sum(-1).numpy(); share = g_[:, ev].sum(1); order = np.argsort(-g_, 1); rank = np.argsort(order, 1)[:, ev].min(1) + 1
                                ent = -(np.clip(g_, 1e-12, None) * np.log(np.clip(g_, 1e-12, None))).sum(1) / np.log(nT)
                                a_[str(li)] = dict(share=[round(float(v), 5) for v in share], rank=[int(v) for v in rank], nent=[round(float(v), 4) for v in ent], last=[round(float(v), 5) for v in g_[:, -1]])
                            AT[q['id']][nm] = dict(G=nT, n_ev=len(ev), **a_)
                        if nm in ORD:
                            for kk in range(1, n): L_[f'{nm}:{pre}{k}@o{kk}_{bud}'] = rd(cache, R1['mp'], mcq(x0, kk), SE)
    if bud == 2048:
        full = {li: (cache.layers[li].keys, cache.layers[li].values) for li in FULL}; set_kv(cache, masked_kv(cache, R1['lay']))
        try:
            for q in qs:
                x0 = QF[q['id']]; n = len(x0['options']); x = mcq(x0); L_ = LG[q['id']]; L_['masked_none_2048'] = rd(cache, R1['mp'], x)
                for kk in range(1, n): L_[f'masked_none@o{kk}_2048'] = rd(cache, R1['mp'], mcq(x0, kk))
                for nm in SEC:
                    if nm == 'R50': continue
                    use_ck(nm)
                    for k in ('own', 'other', 'mean'):
                        L_[f'{nm}:masked_{k}_2048'] = rd(cache, R1['mp'], x, SEC[nm][k])
                        if nm in ORD:
                            for kk in range(1, n): L_[f'{nm}:masked_{k}@o{kk}_2048'] = rd(cache, R1['mp'], mcq(x0, kk), SEC[nm][k])
        finally: set_kv(cache, full)
t00 = time.time()
for t in todo:
    if os.path.exists(f'{OUT}/{t}.jsonl'): continue
    t0 = time.time(); s = BYV[t]; qs = [q for q in s['qs'] if q['fmt'] == 'mc']; LG = {q['id']: {} for q in qs}; AT = {q['id']: {} for q in qs}; INFO = {}; R1 = None
    for bud in (2048, 8192):
        R1 = load_vc(f'{VC}/{t}_{bud}.pt', s); run_stream(R1, s, LG, AT); INFO[str(bud)] = R1['info']
        if bud != 8192: del R1; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], n_opt=len(QF[q['id']]['options']), whole=QF[q['id']]['whole'],
                 dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'], **R1['BL'][q['id']], lg=dict(LG[q['id']], qonly=R1['QO'][q['id']]), att=AT[q['id']]) for q in qs if LG[q['id']]]
    rows.append(dict(kind='stream', target=t, partner=s['partner'], nT=s['nT'], info=INFO, gpu=GPU, ckpts={nm: CKD[nm]['path'] for nm in CKD}, gates={nm: CKD[nm]['gate']['gate.g'].tolist() for nm in CKD}, checks=CH, total=round(time.time() - t0, 1)))
    with open(f'{OUT}/{t}.jsonl.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OUT}/{t}.jsonl.tmp', f'{OUT}/{t}.jsonl'); print('STREAM', t, len(rows) - 1, round(time.time() - t0, 1), flush=True); del R1; torch.cuda.empty_cache()
print('ALL_DONE', round(time.time() - t00), 'peak_gb', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
