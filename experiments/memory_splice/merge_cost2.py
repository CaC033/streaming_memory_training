"""Task-defined merge cost between adjacent 16 s chunks (interrupted splices, clean test streams). Base-model stream with the 4096-token window.
For every chunk we keep: its exact KV (all 8 full-attention layers, pre-RoPE keys + values, own positions), the writer's per-query accumulator
(p, z) from runs/c8_bound8L, mean visual states at the layer-7/15/23/31 inputs, and 64 random query vectors per layer (post q_norm + RoPE).
Offline, for each adjacent pair (k, k+1) and each later chunk j in [k+6, k+13] (after the pair has left the window), the reference is attention of
chunk j's queries over the EXACT tokens of chunks k and k+1. Two memory versions of the same pair: kept as two units (2 x 16 tokens) or merged
into one unit (16 tokens, exact accumulator merge). merge cost = error(merged) - error(two units), relative attention-output error, mean over
layers and queries; also the same with 1 - cosine (scale-free). Writer-free: read_dist = 1 - cos between what later queries read from
chunk k alone and from chunk k+1 alone (exact tokens). Labels: same source segment (same video visit) or not, whether evidence is involved, plus consecutive change features."""
import os, sys, json, math, argparse, numpy as np, torch
import torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=60); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; m, K = 16, 8; NQ = 64; LAG0, LAG1 = 6, 13
st = torch.load('runs/c8_bound8L/ckpt.pt', map_location='cpu', weights_only=False); writer = Writer4(m=m, K=K, route='bound', merge='exact', span=2).to(DEV)
print(writer.load_state_dict(st['writer'], strict=False), flush=True); writer.eval()
def att(q, Kt, Vt):          # q (Hq, nq, d); Kt/Vt (Hk, N, d)
    rep = q.shape[0] // Kt.shape[0]; Kr = Kt.float().repeat_interleave(rep, 0); Vr = Vt.float().repeat_interleave(rep, 0)
    return torch.softmax(q.float() @ Kr.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1) @ Vr
ALL = json.load(open('data/interrupt_test.json'))[:args.n]; samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
os.makedirs('results/mcost2', exist_ok=True); out = open(f'results/mcost2/part{args.part}.jsonl', 'w')
for si, s in enumerate(samples):
    S = build_gpu(build_cpu(s)); nC = len(S['spans']); P = S['P']; seed_of(s['qid']); EVC = set(all_ev_chunks(s))
    T1, ivs = 0, []
    for j_, seg in enumerate(s['segments']):
        n_ = len(np.arange(seg['start'] + 0.5, seg['end'], 1.0))
        if n_: ivs.append((T1, T1 + n_, j_)); T1 += n_
    segof = {c_: max(ivs, key=lambda x: max(0, min(c_ * CH + CH, x[1]) - max(c_ * CH, x[0])))[2] for c_ in range(nC)}
    purity = {c_: max(max(0, min(c_ * CH + CH, x[1]) - max(c_ * CH, x[0])) for x in ivs) / CH for c_ in range(nC)}
    role = {j_: seg['role'] for j_, seg in enumerate(s['segments'])}; video = {j_: seg['video'] for j_, seg in enumerate(s['segments'])}
    KV, ACC, FEAT, QS, MP = {}, {}, {}, {}, {}
    with torch.no_grad():
        cache = fwd(S, 0, P, None); win = []
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']
            pos = S['pos'][:, :, a_:b_]; MP[k] = maxpos(S, k)
            ACC[k] = writer.compress_acc(H); FEAT[k] = {li: H[li].float().mean(0).cpu() for li in (7, 15, 23, 31)}
            kv_k, q_k = [], []
            for li in FULL:
                attn = lm.layers[li].self_attn; h = H[li]; L_ = h.shape[0]
                kp = attn.k_norm(attn.k_proj(h).view(L_, -1, attn.head_dim)); vv = attn.v_proj(h).view(L_, -1, attn.head_dim); cs, sn = lm.rotary_emb(h[None], pos)
                kk_ = kp.transpose(0, 1)[None]; kr, _ = apply_rotary_pos_emb(kk_, kk_, cs, sn); kv_k.append((kr[0].half(), vv.transpose(0, 1).half()))
                q_k.append(queries(H, li, pos, n=NQ)[0].half())
            KV[k] = kv_k; QS[k] = q_k
            win.append((k, b_ - a_)); keep = keep_recent(win, W)
            if len(keep) < len(win): apply_keep(cache, win, keep, P); win = keep
        del cache
        def unit(ks):
            p, z = ACC[ks[0]]
            for kk in ks[1:]: p, z = writer.combine(p, z, *ACC[kk])
            return dict(tok=writer.adapt(p), pos=MP[ks[-1]])
        for k in range(nC - 1):
            js = [j for j in range(k + LAG0, min(nC, k + LAG1 + 1))]
            if not js: break
            Gsep = writer.kv(dict(items=[unit([k]), unit([k + 1])])); Gm = writer.kv(dict(items=[unit([k, k + 1])]))
            es, em, cs_, cm_, rd, rdn = [], [], [], [], [], []; RO = {}
            for i in range(len(FULL)):
                Kx = torch.cat([KV[k][i][0], KV[k + 1][i][0]], 1); Vx = torch.cat([KV[k][i][1], KV[k + 1][i][1]], 1)
                q = torch.cat([QS[j][i] for j in js], 1)
                o_ref = att(q, Kx, Vx); den = (o_ref ** 2).sum(-1) + 1e-8
                o_s = att(q, Gsep[i][0][0], Gsep[i][1][0]); o_m = att(q, Gm[i][0][0], Gm[i][1][0])
                es.append(float((((o_s - o_ref) ** 2).sum(-1) / den).mean())); em.append(float((((o_m - o_ref) ** 2).sum(-1) / den).mean()))
                cs_.append(float((1 - F.cosine_similarity(o_s, o_ref, dim=-1)).mean())); cm_.append(float((1 - F.cosine_similarity(o_m, o_ref, dim=-1)).mean()))
                o_a = att(q, KV[k][i][0], KV[k][i][1]); o_b = att(q, KV[k + 1][i][0], KV[k + 1][i][1])
                rd.append(float((1 - F.cosine_similarity(o_a, o_b, dim=-1)).mean()))
                rdn.append(float((((o_a - o_b) ** 2).sum(-1) / (0.5 * ((o_a ** 2).sum(-1) + (o_b ** 2).sum(-1)) + 1e-8)).mean()))
                for nm_, jj in [('self', [k + 1]), ('next', [k + 2] if k + 2 < nC else []), ('next3', [j for j in (k + 2, k + 3, k + 4) if j < nC])]:
                    if not jj: continue
                    qo = torch.cat([QS[j][i] for j in jj], 1); oa = att(qo, KV[k][i][0], KV[k][i][1]); ob = att(qo, KV[k + 1][i][0], KV[k + 1][i][1])
                    RO.setdefault(nm_, []).append(float((1 - F.cosine_similarity(oa, ob, dim=-1)).mean()))
            chg = {f'chg_L{li}': round(1 - float(F.cosine_similarity(FEAT[k][li], FEAT[k + 1][li], dim=0)), 5) for li in (7, 15, 23, 31)}
            sa, sb = segof[k], segof[k + 1]
            r = dict(qid=s['qid'], k=k, nC=nC, same_seg=sa == sb, same_video=video[sa] == video[sb], role_a=role[sa], role_b=role[sb],
                     ev_a=k in EVC, ev_b=(k + 1) in EVC, pur_a=round(purity[k], 3), pur_b=round(purity[k + 1], 3), nq_chunks=len(js),
                     err_two=round(float(np.mean(es)), 5), err_merged=round(float(np.mean(em)), 5), cost=round(float(np.mean(em) - np.mean(es)), 5),
                     cost_by_layer=[round(b - a, 5) for a, b in zip(es, em)],
                     cos_err_two=round(float(np.mean(cs_)), 5), cos_err_merged=round(float(np.mean(cm_)), 5), cos_cost=round(float(np.mean(cm_) - np.mean(cs_)), 5),
                     read_dist=round(float(np.mean(rd)), 5), read_dist_by_layer=[round(x, 5) for x in rd], read_dist_sq=round(float(np.mean(rdn)), 5), **{f'read_dist_online_{a}': round(float(np.mean(b)), 5) for a, b in RO.items()}, **chg)
            out.write(json.dumps(r) + '\n')
        out.flush()
    print(si, s['qid'], nC, flush=True); del KV, QS, ACC; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
