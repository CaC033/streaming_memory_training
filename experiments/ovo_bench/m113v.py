"""ovo-113 validation part (2026-11-14, user-approved; round-19 cards 2, 5, 3; no training). ovo-111 step-150 gates and LoRA
(results/r111/train/val_step150.pt); 20 validation streams on the results/r111/valcache snapshots; reads as the m111t.py diagnosis path.
Per question, at 2K kept / 2K evidence span deleted / 8K kept (key '<cond prefix><read>_<bud>'):
 references: none; own / other / mean with the ovo-111 projector (other = partner's WeMM by time proportion written from this stream's
   snapshots; mean = per-position mean over groups of K and V).
 card 2: own_or / other_or / mean_or (orthogonal word map) and own_rg / other_rg / mean_rg (least-squares word map), m113lib.map_soft.
 card 5: own_c5 / other_c5 / mean_c5 = the three reference sections with values minus their group mean (m113lib.sub_mean).
 card 3 step 2: c3own_<tau> / c3oth_<tau> / c3shuf_<tau>: group weights softmax(raw cos(option, segment WeMM) / tau) (m113lib.attn113);
   own = own section + own addresses; oth = other section + the other video's addresses; shuf = own section + own addresses permuted over
   groups (seed seed_of(target) + 3). tau in TAUS; tau is chosen on this validation set only (an113.py).
Card 3 step 1 (2K, detail store masked = prompt prefix + recent window, as m111t 'mask'): masked_none / masked_own / masked_other /
 masked_evown / masked_evoth (only the true evidence groups q['ev_segs'], own vs other at the same slots).
Also stored: lf_own / lf_oth = per option max raw cosine over all segments (late fusion arm, an113.py).
Smoke checks on the first stream of each job (exit 3 on failure): card 2 generic path with the ovo-111 projector = own (bitwise);
card 5 identical groups -> values 0 and reads = none (bitwise, kept and deleted); card 3 equal cosines (uniform weights) on identical groups vs
the normal read, and tau -> 0 with one shared cosine row vs the normal read of the argmax group alone (max letter-score difference);
g = 0 -> every new read = none (bitwise)."""
import os, sys, json, time, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default='results/r111/train/val_step150.pt'); ap.add_argument('--init', default='results/r107/train_qw/val_step200.pt')
ap.add_argument('--val', default='data/vmt/streams_val2.json'); ap.add_argument('--pick', default='results/r111/val_pick.json'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', default='results/r113/val'); ap.add_argument('--pad', type=float, default=1.0); ap.add_argument('--limit_q', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
import m113lib as X3
LORAP = LZ.install(lm, FULL, 16, 16.0); LZ.patch_writes(_m6); GP = MG.GATE['g']
GPU = torch.cuda.get_device_name(0); VC = f'{B}/results/r111/valcache'; OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
proj = load_proj100(f'{B}/{args.init}'); X3.load_map()
TAUS = [0.005, 0.01, 0.02, 0.04]
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return torch.from_numpy(np.concatenate([tiles(pc) for pc in s['pieces']])).to(DEV)
def by_prop(Wp, nT): return Wp[torch.clamp((torch.arange(nT, device=DEV).float() * len(Wp) / nT).floor().long(), max=len(Wp) - 1)]
def mcq(x, k=0): n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
rnd = lambda t: [round(float(a), 4) for a in t]
def load_ck(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; gsd = {k: ck.pop(k) for k in list(ck) if k.startswith('gate.')}; ck.pop('VIS_RMS', None)
    proj.load_state_dict({k: v.float() for k, v in ck.items()}); return LZ.load(lsd), MG.gate_load(gsd)
def load_vc(path, s):
    d = torch.load(path, map_location='cpu', weights_only=False); d['cache'] = cache_from(d.pop('END')); d['s'] = s; d['starts'] = d['starts'].to(DEV)
    d['lay'] = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in L_.items()} for L_ in d['lay']]; return d
def hm_of(R1, q): a, b = MG.ev_window(R1['s'], q, QF, args.pad); return MG.make_hm(R1['cache'], R1['lay'], R1['starts'], a, b)
def gates(): return [[round(float(x), 5) for x in row] for row in GP.detach().cpu()]
TX = {}
def opts_vec(stem, qid):
    if stem not in TX:
        z = np.load(f'{B}/results/r111/text/{stem}.npz'); TX[stem] = ({i: j for j, i in enumerate(z['ids'])}, np.concatenate([[0], np.cumsum(z['nopt'])]), z['tqo'].astype(np.float32))
    ix, off, tqo = TX[stem]; j = ix[qid]; return tqo[off[j]:off[j + 1]]
VS = json.load(open(f'{B}/{args.val}')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/{args.pick}'))['targets']
nq_ = {t: len([q for q in BYV[t]['qs'] if q['fmt'] == 'mc']) for t in PK}; load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for t in sorted(PK, key=lambda t: (-nq_[t], t)): j = int(np.argmin(load_)); assign[j].append(t); load_[j] += nq_[t]
todo = assign[args.part]
nl = load_ck(f'{B}/{args.ckpt}'); proj.eval(); G0 = GP.detach().clone(); print('checkpoint', args.ckpt, 'loaded', nl, 'gpu', GPU, 'streams', todo, flush=True)
CONDS = [(2048, ''), (2048, 'del_'), (8192, '')]
CH = dict(gpu=GPU); FIRST = [True]
def rdq(cache, mp, x, SE=None, W=None):
    X3.C3['W'] = W
    try: return rnd(qa_read(cache, mp, x, *SE)[1]) if SE is not None else rnd(qa_read(cache, mp, x)[1])
    finally: X3.C3['W'] = None
@torch.no_grad()
def run_stream(R1, s, LG, META):
    bud = R1['bud']; cache = R1['cache']; nT = R1['nT']; G = groups_for(nT); assert len(G) == nT; nG = len(G); qs = [q for q in s['qs'] if q['fmt'] == 'mc']
    if args.limit_q: qs = qs[:args.limit_q]
    Wo = W_of(s); Wpf = W_of(BYV[s['partner']]); Wx = by_prop(Wpf, nT)
    soft = {'own': proj(Wo), 'other': proj(Wx), 'own_or': X3.map_soft(Wo, 'or'), 'other_or': by_prop(X3.map_soft(Wpf, 'or'), nT), 'own_rg': X3.map_soft(Wo, 'rg'), 'other_rg': by_prop(X3.map_soft(Wpf, 'rg'), nT)}
    SEC = {}
    for k, sf in soft.items(): K_, V_, G_ = section_of(R1, sf); SEC[k] = sec_mean(K_, V_, G_)
    for a in ('', '_or', '_rg'): SEC['mean' + a] = X3.mean_sec(SEC['own' + a], nG)
    for k in ('own', 'other', 'mean'): SEC[k + '_c5'] = X3.sub_mean(SEC[k], nG)
    if FIRST[0]:
        META['soft_rms'] = {k: round(float(v.float().pow(2).mean().sqrt()), 5) for k, v in soft.items()}
        K2, V2, _ = section_of(R1, proj(Wo)); E2 = sec_mean(K2, V2, G)
        CH['c2_generic_path_bitwise'] = all(torch.equal(E2[0][li][0], SEC['own'][0][li][0]) and torch.equal(E2[0][li][1], SEC['own'][0][li][1]) for li in FULL)
    perm = np.random.default_rng(seed_of(s['target']) + 3).permutation(nG); META['perm'] = [int(v) for v in perm]
    LAB = {}; SIM = {}
    for q in qs:
        x0 = QF[q['id']]; n = len(x0['options']); O = opts_vec(q.get('stem', s['target']), q['id']); assert len(O) == n
        LAB[q['id']] = X3.opt_labels(prompt_ids(mcq(x0))[0], n); So = X3.cosm(O, Wo.cpu().numpy()); Sx = X3.cosm(O, Wx.cpu().numpy()); SIM[q['id']] = (So, Sx, So[:, perm])
        META.setdefault('lf', {})[q['id']] = dict(own=[round(float(v), 5) for v in So.max(1)], oth=[round(float(v), 5) for v in Sx.max(1)])
    if FIRST[0]:
        q3 = qs[:3]; ok = 0; tot = 0
        for q in q3:
            x = mcq(QF[q['id']]); ok += int(rdq(cache, R1['mp'], x, sec_mean(K2, V2, G)) == rdq(cache, R1['mp'], x, SEC['own'])); tot += 1
        CH['c2_generic_reads'] = f'{ok}/{tot}'
        SS = X3.same_groups(SEC['own'], nG, 0); S5 = X3.sub_mean(SS, nG); CH['c5_identical_values_zero'] = all(bool((S5[0][li][1] == 0).all()) for li in FULL)
        ok = 0; tot = 0
        for q in q3:
            x = mcq(QF[q['id']])
            for hm in (None, hm_of(R1, q)[0]):
                with MG.deletion(hm): ok += int(rdq(cache, R1['mp'], x, S5) == rdq(cache, R1['mp'], x)); tot += 1
        CH['c5_identical_reads_equal_none'] = f'{ok}/{tot}'
        d1 = []; d2 = []; am = 0
        for q in q3:
            x = mcq(QF[q['id']]); lab = LAB[q['id']]; nq = len(lab); n = len(x['options'])
            a = rdq(cache, R1['mp'], x, SS, X3.c3_weights(np.zeros((n, nG)), 0.01, lab)); b = rdq(cache, R1['mp'], x, SS); d1.append(max(abs(u - v) for u, v in zip(a, b)))
            row = np.linspace(0.0, 0.1, nG)[np.random.default_rng(0).permutation(nG)]; gs = int(np.argmax(row))
            a = rdq(cache, R1['mp'], x, SEC['own'], X3.c3_weights(np.tile(row, (n, 1)), 1e-6, lab)); b = rdq(cache, R1['mp'], x, X3.pick_groups(SEC['own'], nG, [gs])); d2.append(max(abs(u - v) for u, v in zip(a, b))); am += int(np.argmax(a) == np.argmax(b))
        CH['c3_uniform_vs_identical_maxdiff'] = max(d1); CH['c3_tau0_vs_single_group_maxdiff'] = max(d2); CH['c3_tau0_same_argmax'] = f'{am}/{len(q3)}'
        GP.data.zero_(); okz = 0; totz = 0
        try:
            for q in qs[:2]:
                x = mcq(QF[q['id']]); n0 = rdq(cache, R1['mp'], x)
                for k in ('own_or', 'other_rg', 'own_c5', 'mean_c5'): okz += int(rdq(cache, R1['mp'], x, SEC[k]) == n0); totz += 1
                okz += int(rdq(cache, R1['mp'], x, SEC['own'], X3.c3_weights(SIM[q['id']][0], 0.01, LAB[q['id']])) == n0); totz += 1
        finally: GP.data.copy_(G0)
        CH['g0_reads_equal_none'] = f'{okz}/{totz}'
        CH['pass'] = bool(CH['c2_generic_path_bitwise'] and CH['c2_generic_reads'] == f'{len(q3)}/{len(q3)}' and CH['c5_identical_values_zero'] and CH['c5_identical_reads_equal_none'] == f'{2 * len(q3)}/{2 * len(q3)}'
                          and CH['c3_uniform_vs_identical_maxdiff'] <= 0.25 and CH['c3_tau0_vs_single_group_maxdiff'] <= 0.125 and am == len(q3) and okz == totz)
        print('CHECK', json.dumps(CH), flush=True)
        if not CH['pass']: sys.exit(3)
        FIRST[0] = False
    for b_, pre in CONDS:
        if b_ != bud: continue
        for q in qs:
            x = mcq(QF[q['id']]); hm = hm_of(R1, q)[0] if pre == 'del_' else None; L_ = LG[q['id']]; So, Sx, Ss = SIM[q['id']]; lab = LAB[q['id']]
            with MG.deletion(hm):
                L_[f'{pre}none_{bud}'] = rdq(cache, R1['mp'], x)
                for k, SE in SEC.items(): L_[f'{pre}{k}_{bud}'] = rdq(cache, R1['mp'], x, SE)
                for tau in TAUS:
                    L_[f'{pre}c3own_{tau}_{bud}'] = rdq(cache, R1['mp'], x, SEC['own'], X3.c3_weights(So, tau, lab))
                    L_[f'{pre}c3oth_{tau}_{bud}'] = rdq(cache, R1['mp'], x, SEC['other'], X3.c3_weights(Sx, tau, lab))
                    L_[f'{pre}c3shuf_{tau}_{bud}'] = rdq(cache, R1['mp'], x, SEC['own'], X3.c3_weights(Ss, tau, lab))
    if bud == 2048:
        full = {li: (cache.layers[li].keys, cache.layers[li].values) for li in FULL}; set_kv(cache, masked_kv(cache, R1['lay']))
        try:
            for q in qs:
                x = mcq(QF[q['id']]); ev = sorted(set(q['ev_segs'])); L_ = LG[q['id']]
                L_['masked_none_2048'] = rdq(cache, R1['mp'], x); L_['masked_own_2048'] = rdq(cache, R1['mp'], x, SEC['own']); L_['masked_other_2048'] = rdq(cache, R1['mp'], x, SEC['other'])
                L_['masked_evown_2048'] = rdq(cache, R1['mp'], x, X3.pick_groups(SEC['own'], nG, ev)); L_['masked_evoth_2048'] = rdq(cache, R1['mp'], x, X3.pick_groups(SEC['other'], nG, ev))
        finally: set_kv(cache, full)
t00 = time.time()
for t in todo:
    if os.path.exists(f'{OUT}/{t}.jsonl'): continue
    t0 = time.time(); s = BYV[t]; qs = [q for q in s['qs'] if q['fmt'] == 'mc']; LG = {q['id']: {} for q in qs}; META = {}; INFO = {}; R1 = None
    for bud in (2048, 8192):
        R1 = load_vc(f'{VC}/{t}_{bud}.pt', s); run_stream(R1, s, LG, META); INFO[str(bud)] = R1['info']
        if bud != 8192: del R1; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], n_opt=len(QF[q['id']]['options']), whole=QF[q['id']]['whole'],
                 dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'], **R1['BL'][q['id']], lg=dict(LG[q['id']], qonly=R1['QO'][q['id']]), lf=META['lf'][q['id']]) for q in qs if LG[q['id']]]
    rows.append(dict(kind='stream', target=t, partner=s['partner'], nT=s['nT'], perm=META.get('perm'), soft_rms=META.get('soft_rms'), info=INFO, gpu=GPU, ckpt=args.ckpt, gates=gates(), checks=CH, taus=TAUS, total=round(time.time() - t0, 1)))
    with open(f'{OUT}/{t}.jsonl.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OUT}/{t}.jsonl.tmp', f'{OUT}/{t}.jsonl'); print('STREAM', t, len(rows) - 1, round(time.time() - t0, 1), flush=True); del R1; torch.cuda.empty_cache()
print('ALL_DONE', round(time.time() - t00), 'peak_gb', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
