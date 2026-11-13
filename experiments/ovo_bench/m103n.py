"""ovo-103 (2) numerics: full KV on Qwen3.5-2B recomputed with a different attention implementation in the full-attention layers:
full_rerun = the default implementation again in the same job (run-to-run floor); full_fp32 = explicit fp32 attention (q, k, v cast to fp32, fp32 scores and softmax, causal mask, GQA), in query blocks of --qblk, for both encoding
and the question pass. The default run (ovo-100) used flash_attention_2 (bf16) for encoding and SDPA with a bf16 float mask for the
question pass. DeltaNet layers and the vision tower are unchanged. TF32 is off. --videos ':'-separated."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--videos', required=True); ap.add_argument('--outdir', default='results/r103/fp32'); ap.add_argument('--qblk', type=int, default=256)
ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
import m78lib, m90lib
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
NCALL = {'enc': 0, 'q': 0}; FLAG = {'fp32': False}
def is_text(module): return FLAG['fp32'] and 'Vision' not in type(module).__name__ and getattr(module, 'layer_idx', None) in FULL
def att32(query, key, value, sc_):
    """query (1, Hq, nq, d), key/value (1, Hk, nk, d) -> (1, nq, Hq, d) in query dtype; causal with nk - nq context keys."""
    Hq, nq, d = query.shape[1], query.shape[2], query.shape[3]; Hk, nk = key.shape[1], key.shape[2]; rep = Hq // Hk; nc = nk - nq
    k32 = key[0].float(); v32 = value[0].float(); out = torch.empty(Hq, nq, d, dtype=torch.float32, device=query.device); j = torch.arange(nk, device=query.device)[None, :]
    for s in range(0, nq, args.qblk):
        e = min(nq, s + args.qblk); q = query[0, :, s:e].float().view(Hk, rep, e - s, d)
        sc = torch.matmul(q, k32[:, None].transpose(-1, -2)) * sc_
        msk = j > (nc + torch.arange(s, e, device=query.device)[:, None]); sc.masked_fill_(msk[None, None], float('-inf'))
        out[:, s:e] = torch.matmul(torch.softmax(sc, -1), v32[:, None]).view(Hq, e - s, d); del sc
    return out.to(query.dtype)[None].transpose(1, 2).contiguous()
_o_enc = m78lib._oatt
def enc32(module, query, key, value, attention_mask, **kw):
    if not is_text(module): return _o_enc(module, query, key, value, attention_mask, **kw)
    NCALL['enc'] += 1; return att32(query, key, value, kw.get('scaling', getattr(module, 'scaling', None))), None
m78lib._oatt = enc32
_o_sdpa = m78lib._sdpa
def q32(module, query, key, value, m, dropout=0.0, scaling=None, is_causal=False, **kw):
    if not is_text(module): return _o_sdpa(module, query, key, value, m, dropout=dropout, scaling=scaling, is_causal=is_causal, **kw)
    NCALL['q'] += 1; return att32(query, key, value, scaling), None
m78lib._sdpa = q32
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
for v in args.videos.split(':'):
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    t0 = time.time(); V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); VCc = vision_all(S)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    LG = {i: {} for i in qs}; te = {}
    with torch.no_grad():
        for nm, fl in (('full_rerun', False), ('full_fp32', True)):   # default implementation rerun (run-to-run floor), then fp32
            FLAG['fp32'] = fl; n0 = dict(NCALL); t1 = time.time(); cf = full_encode(S, VCc); te[nm] = round(time.time() - t1, 1)
            for i in qs: LG[i][nm] = rd(cf, mp, suffix(QALL[i], post_q))
            del cf; torch.cuda.empty_cache()
            if fl: assert NCALL['enc'] > n0['enc'] and NCALL['q'] - n0['q'] >= len(qs) * len(FULL), NCALL
            else: assert NCALL == n0, NCALL
    rows = [dict(kind='q', id=i, video=v, gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, sec_encode=te, total=round(time.time() - t0, 1), calls=dict(NCALL), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'encode s', te, 'total', vrow['total'], 'GB', vrow['gb_peak'], 'calls', NCALL, 'right', {k: sum(int(np.argmax(LG[i][k])) == QALL[i]['gt'] for i in qs) for k in LG[qs[0]]}, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
