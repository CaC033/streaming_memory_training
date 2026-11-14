"""ovo-112 (2026-11-14, user-approved): where the gain of the trained segment read (ovo-111 step 150) comes from. One job = a list of stream
pairs of the 20 validation streams (results/r111/valcache snapshots); every read of a stream runs in the same job on the same card.
Reads (gated segment path of m111g, LoRA active only while writing, ovo-111 val_step150.pt), per question, at 2K kept / 2K evidence span deleted
(detail-store entries of the evidence +- 1 s, m111g.make_hm) / 8K kept:
 references (rerun here): none, own, other (= partner's WeMM vectors by time proportion, written from this stream's snapshots, as ovo-111),
   mean (each of the 10 entry positions averaged over all groups, as the ovo-111 diagnosis).
 A (section rearranged; groups = segments, never merged; evidence groups = q['ev_segs'] as ovo-111). Moving a segment's entries to another slot
   re-rotates the rotary part of its keys (first 64 of 256 dims, plain 1-D RoPE since all three position components are equal for the written
   tokens) by TPOS[slot] - TPOS[source]; values unchanged. (The section softmax is order-free, so a shuffle without re-rotation is a no-op.)
   shuf1 / shuf2: own segments permuted over the slots (rng seed seed_of(target) + 1 / + 2), content re-rotated to its new slot.
   far: each evidence group's entries replaced by those of the non-evidence own group farthest from it (re-rotated to the evidence slot).
   evx: only the evidence groups replaced by the other-video segments of the same slots. evonly_x: evidence groups own, all other slots other.
   evonly_m: evidence groups own, all other slots the mean segment.
 B (write snapshot x soft-token input). The partner streams of the ovo-111 'other' read have no cached snapshots; the donor is the validation
   stream paired with this one by segment count (sorted by nT, adjacent pairs), whose snapshots are cached. Donor segment for slot t =
   floor(t * nT_donor / nT); write positions stay this stream's TPOS[t] (read-side geometry unchanged).
   bdo: donor WeMM x own snapshot; bod: own WeMM x donor snapshot; bdd: donor WeMM x donor snapshot; bop: own WeMM x prefix-only snapshot (C0).
   (own WeMM x own snapshot = own; checked bitwise.)
 C (option order): mcq(x, k), k = 1..n-1 (cyclic), reads none / own / other / mean; key '<read>@o<k>' holds the scores in the rotated order.
Smoke checks on the first stream of every job (exit 3 on failure): identity shuffle bitwise; re-rotation = model RoPE composition; own WeMM x own
snapshot through the generic write path bitwise; assembly identities; option-order mapping and order 0 = reference; g = 0 -> every read = none.
Output: <out>/<target>.jsonl (one row per question + one stream row)."""
import os, sys, json, time, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default='results/r111/train/val_step150.pt'); ap.add_argument('--init', default='results/r107/train_qw/val_step200.pt')
ap.add_argument('--val', default='data/vmt/streams_val2.json'); ap.add_argument('--pick', default='results/r111/val_pick.json'); ap.add_argument('--pairs', default='')
ap.add_argument('--out', default='results/r112/run'); ap.add_argument('--pad', type=float, default=1.0); ap.add_argument('--limit_q', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _arope
LORAP = LZ.install(lm, FULL, 16, 16.0); LZ.patch_writes(_m6); GP = MG.GATE['g']
GPU = torch.cuda.get_device_name(0); VC = f'{B}/results/r111/valcache'; OUT = f'{B}/{args.out}'; os.makedirs(OUT, exist_ok=True)
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
proj = load_proj100(f'{B}/{args.init}')
# ---- helpers copied from m111t.py (same definitions)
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
# ---- re-rotation of written keys (rotary part = first RD dims, 1-D RoPE)
INV = lm.rotary_emb.inv_freq.detach().float().to(DEV); RD = 2 * INV.numel(); assert RD == 64, RD
def rerot(K, delta):
    """K: (..., L, 256) keys already rotated at positions p -> the same keys rotated at p + delta (fp32 math, cast back)."""
    f = INV * float(delta); emb = torch.cat([f, f]); c_, s_ = emb.cos(), emb.sin(); x = K.float(); xr = x[..., :RD]
    rh = torch.cat([-xr[..., RD // 2:], xr[..., :RD // 2]], -1); return torch.cat([xr * c_ + rh * s_, x[..., RD:]], -1).to(K.dtype)
def moved(K, src, dst, TP):
    """entries of segment src placed at slot dst: {li: (NKV, 10, d)} re-rotated by TPOS[dst] - TPOS[src]."""
    return {li: rerot(K[li][src], TP[dst] - TP[src]) for li in FULL}
mean_ = lambda K: K.float().mean(0, keepdim=True).to(K.dtype).expand_as(K).contiguous()
def clone(K): return {li: K[li].clone() for li in FULL}
# ---- data
VS = json.load(open(f'{B}/{args.val}')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/{args.pick}'))['targets']
SRT = sorted(PK, key=lambda t: (BYV[t]['nT'], t)); PAIRS = [(SRT[2 * i], SRT[2 * i + 1]) for i in range(len(SRT) // 2)]
_pf = f'{B}/results/r112/pairs.json.{os.getpid()}'; json.dump(dict(pairs=PAIRS, nT={t: BYV[t]['nT'] for t in PK}, rule='validation picks sorted by (nT, target), adjacent pairs'), open(_pf, 'w'), indent=1); os.replace(_pf, f'{B}/results/r112/pairs.json')
todo = [PAIRS[int(i)] for i in args.pairs.replace('+', ',').split(',')] if args.pairs else PAIRS   # '+' also accepted (sbatch --export splits on commas)
nl = load_ck(f'{B}/{args.ckpt}'); proj.eval(); G0 = GP.detach().clone(); print('checkpoint', args.ckpt, 'loaded', nl, 'gpu', GPU, 'pairs', todo, flush=True)
CONDS = [(2048, ''), (2048, 'del_'), (8192, '')]
CH = dict(gpu=GPU); FIRST = [True]
@torch.no_grad()
def build(R1, s, D1, sdon):
    """all stream-level sections of stream s (own cache R1, donor raw valcache D1 with SNAP/nT, donor stream sdon)."""
    nT = R1['nT']; TP = {t: int(R1['TPOS'][t]) for t in range(nT)}
    so = proj(W_of(s)); sx = proj(by_prop(W_of(BYV[s['partner']]), nT)); sd = proj(by_prop(W_of(sdon), nT))
    Ko, Vo, G = section_of(R1, so); assert len(G) == nT
    Kx, Vx, _ = section_of(R1, sx); Kdo, Vdo, _ = section_of(R1, sd)
    FD = dict(nT=nT, SNAP={t: D1['SNAP'][min(int(t * D1['nT'] / nT), D1['nT'] - 1)] for t in range(nT)}, TPOS=R1['TPOS'])
    Kod, Vod, _ = section_of(FD, so); Kdd, Vdd, _ = section_of(FD, sd)
    FP = dict(nT=nT, SNAP={t: R1['C0'] for t in range(nT)}, TPOS=R1['TPOS']); Kop, Vop, _ = section_of(FP, so)
    Km = {li: mean_(Ko[li]) for li in FULL}; Vm = {li: mean_(Vo[li]) for li in FULL}
    SEC = {'own': sec_mean(Ko, Vo, G), 'other': sec_mean(Kx, Vx, G), 'mean': sec_mean(Km, Vm, G), 'bdo': sec_mean(Kdo, Vdo, G), 'bod': sec_mean(Kod, Vod, G),
           'bdd': sec_mean(Kdd, Vdd, G), 'bop': sec_mean(Kop, Vop, G)}
    PERM = {}
    for r in (1, 2):
        pm = np.random.default_rng(seed_of(s['target']) + r).permutation(nT); PERM[r] = [int(v) for v in pm]; Ks = clone(Ko); Vs = clone(Vo)
        for j in range(nT):
            m_ = moved(Ko, int(pm[j]), j, TP)
            for li in FULL: Ks[li][j] = m_[li]; Vs[li][j] = Vo[li][int(pm[j])]
        SEC[f'shuf{r}'] = sec_mean(Ks, Vs, G)
    if FIRST[0]:
        # smoke 1: identity shuffle through the re-rotation path = own, bitwise
        Ks = clone(Ko)
        for j in range(nT):
            m_ = moved(Ko, j, j, TP)
            for li in FULL: Ks[li][j] = m_[li]
        CH['s1_identity_shuffle_bitwise'] = all(torch.equal(Ks[li], Ko[li]) for li in FULL)
        # smoke 2: re-rotation equals the model's own RoPE at the shifted positions (random raw keys, fp32)
        kr = torch.randn(1, 2, GWS, 256, device=DEV); a0, b0 = TP[0], TP[nT - 1]
        def rope(p0):
            pid = (p0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1); cs, sn = lm.rotary_emb(kr, pid); return _arope(kr, kr, cs, sn)[1]
        ka, kb = rope(a0), rope(b0); err = float((rerot(ka, b0 - a0) - kb).abs().max() / kb.abs().max()); CH['s2_rerot_vs_model_rope_relerr'] = err; CH['s2_positions'] = [a0, b0]
        # smoke 3: own WeMM x own snapshot through the generic (fake-R1) write path = own, bitwise
        FO = dict(nT=nT, SNAP=R1['SNAP'], TPOS=R1['TPOS']); K3, V3, _ = section_of(FO, so)
        CH['s3_generic_write_bitwise'] = all(torch.equal(K3[li], Ko[li]) and torch.equal(V3[li], Vo[li]) for li in FULL)
    return dict(Ko=Ko, Vo=Vo, Kx=Kx, Vx=Vx, Km=Km, Vm=Vm, G=G, TP=TP, SEC=SEC, PERM=PERM)
@torch.no_grad()
def qsecs(X, ev):
    """question-level sections (evidence groups ev)."""
    Ko, Vo, Kx, Vx, Km, Vm, G, TP = (X[k] for k in ('Ko', 'Vo', 'Kx', 'Vx', 'Km', 'Vm', 'G', 'TP')); nT = len(G); out = {}; src = {}
    rest = [f for f in range(nT) if f not in ev]
    if rest:
        Kf, Vf = clone(Ko), clone(Vo)
        for e in ev:
            f = max(rest, key=lambda f_: (abs(f_ - e), f_)); src[e] = f; m_ = moved(Ko, f, e, TP)
            for li in FULL: Kf[li][e] = m_[li]; Vf[li][e] = Vo[li][f]
        out['far'] = sec_mean(Kf, Vf, G)
    def splice(Kb, Vb, Ke, Ve):
        K_, V_ = clone(Kb), clone(Vb)
        for li in FULL: K_[li][ev] = Ke[li][ev]; V_[li][ev] = Ve[li][ev]
        return K_, V_
    out['evx'] = sec_mean(*splice(Ko, Vo, Kx, Vx), G); out['evonly_x'] = sec_mean(*splice(Kx, Vx, Ko, Vo), G); out['evonly_m'] = sec_mean(*splice(Km, Vm, Ko, Vo), G)
    return out, src
def run_stream(R1, s, D1, sdon, LG, META, smoke):
    X = build(R1, s, D1, sdon); bud = R1['bud']; cache = R1['cache']; qs = [q for q in s['qs'] if q['fmt'] == 'mc']
    if args.limit_q: qs = qs[:args.limit_q]
    if smoke:
        q0 = qs[0]; ev = sorted(set(q0['ev_segs']))
        K_, V_ = clone(X['Ko']), clone(X['Vo'])
        for li in FULL: K_[li][ev] = X['Ko'][li][ev]; V_[li][ev] = X['Vo'][li][ev]
        CH['s4_splice_identity_bitwise'] = all(torch.equal(K_[li], X['Ko'][li]) and torch.equal(V_[li], X['Vo'][li]) for li in FULL)
        ok = True
        for q in qs:
            x = QF[q['id']]; n = len(x['options'])
            for k in range(n):
                y = mcq(x, k); ok &= all(y['options'][i] == x['options'][(i + k) % n] for i in range(n)) and y['options'][y['gt']] == x['options'][x['gt']]
        CH['s5_order_mapping'] = bool(ok)
        same = 0; tot = 0
        for q in qs[:4]:
            x = mcq(QF[q['id']]); a = rnd(qa_read(cache, R1['mp'], x, *X['SEC']['own'])[1]); b = rnd(qa_read(cache, R1['mp'], mcq(QF[q['id']], 0), *X['SEC']['own'])[1])
            same += int(a == b); tot += 1
        CH['s5_order0_equals_reference'] = f'{same}/{tot}'
        GP.data.zero_(); okz = 0; totz = 0
        try:
            for q in qs[:3]:
                x = mcq(QF[q['id']]); ev = sorted(set(q['ev_segs'])); QS, _ = qsecs(X, ev)
                for hm in (None, hm_of(R1, q)[0]):
                    with MG.deletion(hm):
                        n0 = rnd(qa_read(cache, R1['mp'], x)[1])
                        for k, E in list(X['SEC'].items()) + list(QS.items()): okz += int(rnd(qa_read(cache, R1['mp'], x, *E)[1]) == n0); totz += 1
        finally:
            GP.data.copy_(G0)
        assert torch.equal(GP.detach(), G0); CH['s6_g0_reads_equal_none'] = f'{okz}/{totz}'
        CH['pass'] = bool(CH['s1_identity_shuffle_bitwise'] and CH['s2_rerot_vs_model_rope_relerr'] < 1e-2 and CH['s3_generic_write_bitwise'] and CH['s4_splice_identity_bitwise']
                          and CH['s5_order_mapping'] and same == tot and okz == totz)
        print('CHECK', json.dumps(CH), flush=True)
        if not CH['pass']: sys.exit(3)
    META['perm'] = X['PERM']
    for b_, pre in CONDS:
        if b_ != bud: continue
        for q in qs:
            ev = sorted(set(q['ev_segs'])); QS, src = qsecs(X, ev); META.setdefault('far_src', {})[q['id']] = {str(k): v for k, v in src.items()}
            x0 = QF[q['id']]; n = len(x0['options']); hm = hm_of(R1, q)[0] if pre == 'del_' else None; L_ = LG[q['id']]
            with MG.deletion(hm):
                x = mcq(x0); L_[f'{pre}none_{bud}'] = rnd(qa_read(cache, R1['mp'], x)[1])
                for k, E in list(X['SEC'].items()) + list(QS.items()): L_[f'{pre}{k}_{bud}'] = rnd(qa_read(cache, R1['mp'], x, *E)[1])
                for kk in range(1, n):
                    y = mcq(x0, kk); L_[f'{pre}none@o{kk}_{bud}'] = rnd(qa_read(cache, R1['mp'], y)[1])
                    for k in ('own', 'other', 'mean'): L_[f'{pre}{k}@o{kk}_{bud}'] = rnd(qa_read(cache, R1['mp'], y, *X['SEC'][k])[1])
    del X
t00 = time.time()
for A_, B_ in todo:
    if all(os.path.exists(f'{OUT}/{t}.jsonl') for t in (A_, B_)): continue
    t0 = time.time(); SS = {t: BYV[t] for t in (A_, B_)}; LG = {t: {q['id']: {} for q in SS[t]['qs'] if q['fmt'] == 'mc'} for t in SS}; META = {t: {} for t in SS}; INFO = {t: {} for t in SS}; BL = {}; QO = {}; TT = {t: 0.0 for t in SS}
    for bud in sorted({b for b, _ in CONDS}):
        R = {t: load_vc(f'{VC}/{t}_{bud}.pt', SS[t]) for t in SS}
        for t, d in ((A_, B_), (B_, A_)):
            t1 = time.time(); smoke = FIRST[0]; run_stream(R[t], SS[t], R[d], SS[d], LG[t], META[t], smoke); FIRST[0] = False; TT[t] += time.time() - t1
            INFO[t][str(bud)] = R[t]['info']; BL[t] = R[t]['BL']; QO[t] = R[t]['QO']
        del R; torch.cuda.empty_cache()
    for t, d in ((A_, B_), (B_, A_)):
        s = SS[t]; qs = [q for q in s['qs'] if q['fmt'] == 'mc']
        rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], n_opt=len(QF[q['id']]['options']), whole=QF[q['id']]['whole'],
                     dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'], **BL[t][q['id']], lg=dict(LG[t][q['id']], qonly=QO[t][q['id']]), far_src=META[t].get('far_src', {}).get(q['id'])) for q in qs if LG[t][q['id']]]
        rows.append(dict(kind='stream', target=t, partner=s['partner'], donor=d, nT=s['nT'], nT_donor=BYV[d]['nT'], perm=META[t].get('perm'), info=INFO[t], gpu=GPU, ckpt=args.ckpt, gates=gates(), checks=CH, total=round(TT[t], 1)))
        with open(f'{OUT}/{t}.jsonl.tmp', 'w') as fo:
            for r_ in rows: fo.write(json.dumps(r_) + '\n')
        os.replace(f'{OUT}/{t}.jsonl.tmp', f'{OUT}/{t}.jsonl'); print('STREAM', t, 'donor', d, len(rows) - 1, round(TT[t], 1), flush=True)
    print('PAIR', A_, B_, round(time.time() - t0, 1), flush=True)
print('ALL_DONE', round(time.time() - t00), 'peak_gb', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
