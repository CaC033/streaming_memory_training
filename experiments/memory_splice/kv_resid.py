"""Equal-byte comparison of detail encodings (interrupted splices, clean test streams). Base-model stream; general memory = boundary-merging writer
(runs/c8_bound8L, 8 units x 16 tokens). At each ask, for every full-attention layer, the reference is attention of the question's last 8 tokens over ALL
evicted tokens (exact KV). Each scheme gets the same bytes as 512 exact tokens (bf16 K+V: 4 KB per token per layer):
  exact 512 (top later-use) | all bytes as 2-bit tokens (group 32, fp16 scale+zero: 3 bits/value -> 2730 tokens) | memory 128 + exact 384 (current) |
  memory 128 + 2048 plainly quantized tokens | memory 128 + 2048 tokens stored as 2-bit residuals w.r.t. their unit's nearest memory token (pre-RoPE).
  Also 4-bit variants. Metric: relative attention-output error and the share of reference attention mass covered by kept tokens."""
import os, sys, json, math, copy, argparse, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=60); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc4 import *
from memc4 import _att
W = 4096; CH = 16; DISTS = [240, 480]; BUDGET = 512; m, K = 16, 8
st = torch.load('runs/c8_bound8L/ckpt.pt', map_location='cpu', weights_only=False); writer = Writer4(m=m, K=K, route='bound', merge='exact', span=2).to(DEV)
print(writer.load_state_dict(st['writer'], strict=False), flush=True); writer.eval()
def quant(x, bits, g=32):
    """asymmetric per-group quantization along the last dim; returns dequantized tensor"""
    sh = x.shape; y = x.float().reshape(-1, g); lo = y.min(1, keepdim=True).values; hi = y.max(1, keepdim=True).values
    s = (hi - lo).clamp_min(1e-8) / (2 ** bits - 1); q = torch.round((y - lo) / s).clamp(0, 2 ** bits - 1); return (q * s + lo).reshape(sh)
def att(q, Kt, Vt):          # q (Hq, nq, d); Kt/Vt (Hk, N, d)
    rep = q.shape[0] // Kt.shape[0]; Kr = Kt.float().repeat_interleave(rep, 0); Vr = Vt.float().repeat_interleave(rep, 0)
    lg = q.float() @ Kr.transpose(-1, -2) / math.sqrt(q.shape[-1]); return torch.softmax(lg, -1) @ Vr, lg
def rope(kpre, cos, sin):     # kpre (N, Hk, d) -> (Hk, N, d)
    k = kpre.transpose(0, 1)[None]; k2, _ = apply_rotary_pos_emb(k, k, cos, sin); return k2[0]
ALL = json.load(open('data/interrupt_test.json'))[:args.n]; samples = [x for i, x in enumerate(ALL) if i % args.nparts == args.part]
RES = []; os.makedirs('results/kvres', exist_ok=True)
for si, s in enumerate(samples):
    S = build_gpu(build_cpu(s)); nC = len(S['spans']); P = S['P']; seed_of(s['qid']); q = s['question']; asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    bank = dict(items=[]); c2u = {}; TOK = {li: dict(k=[], v=[], cos=[], sin=[]) for li in FULL}; SC = []; CHID = []
    with torch.no_grad():
        cache = fwd(S, 0, P, None); win = []; use = {}; Hs = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']; Hs[k] = H
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); Hk = Hs.pop(kk); pos = S['pos'][:, :, S['spans'][kk][0]:S['spans'][kk][1]]
                    for li in FULL:
                        attn = lm.layers[li].self_attn; h = Hk[li]; L_ = h.shape[0]
                        kp = attn.k_norm(attn.k_proj(h).view(L_, -1, attn.head_dim)); vv = attn.v_proj(h).view(L_, -1, attn.head_dim); cs, sn = lm.rotary_emb(h[None], pos)
                        TOK[li]['k'].append(kp.half()); TOK[li]['v'].append(vv.half()); TOK[li]['cos'].append(cs); TOK[li]['sin'].append(sn)
                    SC.append(u.float()); CHID.append(torch.full((len(u),), kk, device=DEV))
                    uid = writer.write(bank, Hk, maxpos(S, kk), k); c2u[kk] = uid
                    for a, b in bank.pop('relabel', []):
                        for c_ in c2u:
                            if c2u[c_] == a: c2u[c_] = b
                apply_keep(cache, win, keep, P); win = keep
            for d in asks.get(k, []):
                if not SC: continue
                mp = maxpos(S, k); c1 = copy.deepcopy(cache)
                sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
                CAP['on'] = True; CAP['H'] = {}
                e = model.get_input_embeddings()(sid[None]); pp = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1); lm(inputs_embeds=e, position_ids=pp, past_key_values=c1, use_cache=True)
                CAP['on'] = False; QH = CAP['H']; del c1
                score = torch.cat(SC); chid = torch.cat(CHID); N = len(score); uid_of = torch.tensor([c2u[int(c_)] for c_ in chid.tolist()], device=DEV)
                items = bank['items']; uids = [it['uid'] for it in items]
                r = dict(qid=s['qid'], d=d, evicted_tokens=N, units=len(items)); per = {}
                for i, li in enumerate(FULL):
                    attn = lm.layers[li].self_attn; hq = QH[li][-8:]
                    qq, _ = torch.chunk(attn.q_proj(hq).view(8, -1, attn.head_dim * 2), 2, dim=-1); qq = attn.q_norm(qq).transpose(0, 1)[None]
                    cs, sn = lm.rotary_emb(hq[None], pp[:, :, -8:]); qq, _ = apply_rotary_pos_emb(qq, qq, cs, sn); qq = qq[0]
                    kpre = torch.cat(TOK[li]['k']).float(); vall = torch.cat(TOK[li]['v']).float(); cos = torch.cat(TOK[li]['cos'], 1); sin = torch.cat(TOK[li]['sin'], 1)
                    Kall = rope(kpre, cos, sin); Vall = vall.transpose(0, 1)
                    o_ref, lg_ref = att(qq, Kall, Vall); p_ref = torch.softmax(lg_ref, -1)
                    G = writer.kv(dict(items=items))[i]; Gk, Gv = G[0][0].float(), G[1][0].float()          # (Hk, 128, d), rotated and gated
                    T = torch.cat([it['tok'][i] for it in items], 0).to(torch.bfloat16); Ng = T.shape[0]
                    gk_pre = attn.k_norm(attn.k_proj(T).view(Ng, -1, attn.head_dim)).float(); gv = (attn.v_proj(T).view(Ng, -1, attn.head_dim) * writer.vgate[i]).float()
                    gunit = torch.tensor([u_ for it in items for u_ in [it['uid']] * it['tok'].shape[1]], device=DEV)
                    order = score.argsort(descending=True)
                    def err(o): return float((((o - o_ref) ** 2).sum(-1) / ((o_ref ** 2).sum(-1) + 1e-8)).mean())
                    def cover(idx): return float(p_ref[:, :, idx].sum(-1).mean())
                    def exact(idx): return Kall[:, idx], Vall[:, idx]
                    def plainq(idx, bits): return rope(quant(kpre[idx], bits), cos[:, idx], sin[:, idx]), quant(vall[idx], bits).transpose(0, 1)
                    def resid(idx, bits):
                        kp = kpre[idx]; vp = vall[idx]; tu = uid_of[idx]; out_k = torch.empty_like(kp); out_v = torch.empty_like(vp)
                        for u_ in tu.unique().tolist():
                            mk = tu == u_; gm = gunit == u_
                            if gm.sum() == 0: out_k[mk] = quant(kp[mk], bits); out_v[mk] = quant(vp[mk], bits); continue
                            bk, bv = gk_pre[gm], gv[gm]                                   # (16, Hk, d)
                            sim = torch.einsum('nhd,ghd->ng', F.normalize(kp[mk], dim=-1), F.normalize(bk, dim=-1)); j = sim.argmax(1)   # nearest memory token (index cost 4 bits, counted)
                            out_k[mk] = bk[j] + quant(kp[mk] - bk[j], bits); out_v[mk] = bv[j] + quant(vp[mk] - bv[j], bits)
                        return rope(out_k, cos[:, idx], sin[:, idx]), out_v.transpose(0, 1)
                    tok_bytes = 2 * 4 * 256 * 2
                    def n_q(bits, reserve=0): return int((BUDGET - reserve) * tok_bytes / (2 * 4 * 256 * (bits + 1) / 8 + 1))
                    sch = {}
                    idx = order[:BUDGET]; o, _ = att(qq, *exact(idx)); sch['exact 512'] = (err(o), cover(idx))
                    for bits in [2, 4]:
                        idx = order[:min(N, n_q(bits))]; o, _ = att(qq, *plainq(idx, bits)); sch[f'all bytes as {bits}-bit tokens ({len(idx)})'] = (err(o), cover(idx))
                    idx = order[:BUDGET - Ng]; Ke, Ve = exact(idx); o, _ = att(qq, torch.cat([Gk, Ke], 1), torch.cat([Gv, Ve], 1)); sch[f'memory {Ng} + exact {len(idx)}'] = (err(o), cover(idx))
                    o, _ = att(qq, Gk, Gv); sch[f'memory {Ng} only'] = (err(o), 0.0)
                    for bits in [2, 4]:
                        idx = order[:min(N, n_q(bits, Ng))]
                        Kq, Vq = plainq(idx, bits); o, _ = att(qq, torch.cat([Gk, Kq], 1), torch.cat([Gv, Vq], 1)); sch[f'memory {Ng} + {bits}-bit plain tokens'] = (err(o), cover(idx))
                        Kr, Vr = resid(idx, bits); o, _ = att(qq, torch.cat([Gk, Kr], 1), torch.cat([Gv, Vr], 1)); sch[f'memory {Ng} + {bits}-bit residual tokens'] = (err(o), cover(idx))
                        o, _ = att(qq, Kr, Vr); sch[f'{bits}-bit residual tokens without memory tokens'] = (err(o), cover(idx))
                        sch[f'  (count of {bits}-bit tokens with memory)'] = (float(len(idx)), 0.0)
                    per[li] = sch
                r['per_layer'] = {str(li): {k_: [round(a, 5), round(b, 4)] for k_, (a, b) in v.items()} for li, v in per.items()}
                RES.append(r); print(s['qid'], d, N, 'layer 23:', {k_: round(v[0], 3) for k_, v in per[23].items()}, flush=True)
                if si < 2 and args.part == 0:
                    torch.save(dict(qid=s['qid'], d=d, score=score.cpu(), chid=chid.cpu(), uid=uid_of.cpu(), layers={li: dict(k=torch.cat(TOK[li]['k']).cpu(), v=torch.cat(TOK[li]['v']).cpu()) for li in (7, 23)}), f'results/kvres/dump_{s["qid"]}_{d}.pt')
    del S, cache, TOK; torch.cuda.empty_cache()
json.dump(RES, open(f'results/kvres/part{args.part}.json', 'w')); print('ALL_DONE', flush=True)
