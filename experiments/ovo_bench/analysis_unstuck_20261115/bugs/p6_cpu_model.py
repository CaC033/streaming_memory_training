
"""CPU-only fp32 probe of the offline segment write/read path (unstuck review 2026-11-15, bug check). Runs the project's own definitions
(memc.py patched only for device / dtype / attention backend; m117 definitions snapshot of ovo-118 exec'd unchanged). No GPU, no training."""
import os, sys, json, time, types, traceback, math, contextlib, collections
t00 = time.time()
HERE = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice'; OUTD = HERE + '/analysis_unstuck_20261115/bugs'
os.environ['MEMC_MODEL'] = '/data/gpfs/projects/punim2888/models/Qwen3.5-2B'; sys.path.insert(0, MS); sys.path.insert(0, HERE)
import torch, numpy as np
NT = int(os.environ.get('SLURM_CPUS_PER_TASK', '8')); torch.set_num_threads(NT); torch.cuda.get_device_name = lambda *a, **k: 'cpu-fp32'
DEADLINE = t00 + float(os.environ.get('PROBE_MINUTES', '38')) * 60
src = open(MS + '/memc.py').read()
for a, b in (("DEV = 'cuda'", "DEV = 'cpu'"), ("os.environ.get('MEMC_DEVMAP', 'cuda')", "'cpu'"), ("dtype=torch.bfloat16, attn_implementation='flash_attention_2'", "dtype=torch.float32, attn_implementation='sdpa'")):
    assert src.count(a) == 1, a; src = src.replace(a, b)
mod = types.ModuleType('memc'); mod.__file__ = MS + '/memc.py'; sys.modules['memc'] = mod; os.chdir(MS); exec(compile(src, MS + '/memc.py', 'exec'), mod.__dict__); os.chdir(HERE)
print('model loaded', round(time.time() - t00), 's threads', NT, 'dtype', next(mod.model.parameters()).dtype, flush=True)
import m106lib; m106lib.set_dn('torch'); print('DeltaNet backend', m106lib.DN, flush=True)
SNAP = HERE + '/results/r118/m117_defs_snapshot.py'; sys.argv = ['m117.py', '--projs', 'P1', '--maxseg', '8', '--smoke_n', '0', '--out', 'analysis_unstuck_20261115/bugs/cpu_out']; __file__ = HERE + '/m117.py'
exec(compile(open(SNAP).read(), SNAP, 'exec'), globals())
print('m117 definitions loaded', round(time.time() - t00), 's | QMP', QMP, 'len(pq)', len(pq), 'FULL', FULL, flush=True)
RES = dict(threads=NT); P1 = PROJ['P1']; assert not P1.training
def save(): json.dump(RES, open(OUTD + '/p6_cpu_model.json', 'w'), indent=1)
def load_lora(path): st = torch.load(f'{B}/{path}', map_location='cpu', weights_only=False); n = LZ.load(st['lora']); print('LoRA', path, 'tensors', n, flush=True); assert n == 24
PROBE = {'on': False, 'p': {}, 's': {}, 'kn': {}}; _prevA = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attnP(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if PROBE['on'] and _m9.TRN['on'] and li in FULL:
        Hq, Hk = query.shape[1], key.shape[1]; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
        s = torch.einsum('hd,hnd->hn', query[0, :, -1].float(), key[0].float().repeat_interleave(Hq // Hk, 0)) * sc_
        PROBE['p'][li] = torch.softmax(s, -1).mean(0).double(); PROBE['s'][li] = s.mean(0).double(); PROBE['kn'][li] = key[0].float().norm(dim=-1).mean(0).double()
    return _prevA(module, query, key, value, attention_mask, **kw)
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attnP
@torch.no_grad()
def write_at(soft, pos0, lora=True):
    reset(c0); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with (LZ.on() if lora else contextlib.nullcontext()): lm(inputs_embeds=e, position_ids=p, past_key_values=c0, use_cache=True)
    E = {li: (c0.layers[li].keys[:, :, N0[li]:].clone(), c0.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}; reset(c0); return E
def catw(Ks): return {li: tuple(torch.cat([e[li][w] for e in Ks], 2) for w in (0, 1)) for li in FULL}
def avg_right(lg, w, gt, n=4):
    S = np.zeros(n)
    for k in range(n):
        sc = np.asarray(lg[f'{w}@o{k}'], float)
        for j in range(n): S[j] += sc[(j - k) % n]
    return int(int(np.argmax(S)) == gt)
cosv = lambda a, b: float((a.flatten().double() @ b.flatten().double()) / (a.flatten().double().norm() * b.flatten().double().norm() + 1e-30))
LVBI = [it for v in VALL for it in lvb_items(v)]; REF = {r['id']: r for r in map(json.loads, open(f'{B}/results/r118/eval/L_final_lvb.jsonl')) if r.get('kind') == 'q'}
ITS = LVBI[::10]; print('questions for parts 1-2:', len(ITS), flush=True)
# ================= part 1 + 2: evidence-only read (ovo-118 arm L weights): fp32 CPU vs saved bf16 GPU scores; per-slot statistics; slot ablation
try:
    load_lora('results/r118/L/final.pt'); LG = {}; SL = collections.defaultdict(list); AT = collections.defaultdict(list); t1 = time.time()
    for qi, it in enumerate(ITS):
        if time.time() > DEADLINE - 14 * 60: print('part 1 stopped by time guard at question', qi, flush=True); break
        x = it['x']; ns = len(it['segs']); mpS = QMP + GWS * ns
        with torch.no_grad(): so, sx = P1(torch.from_numpy(it['Wo']).to(DEV)), P1(torch.from_numpy(it['Wx']).to(DEV))
        Ko = [write1(so[j], j, True) for j in range(ns)]; Kx = [write1(sx[j], j, True) for j in range(ns)]; Kf = write1(so[0], 0, False); Eo, Ex = catw(Ko), catw(Kx)
        soft_i = torch.tensor([j * GWS + r for j in range(ns) for r in range(1, 9)]); mark_i = torch.tensor([j * GWS + r for j in range(ns) for r in (0, 9)])
        sub = lambda E, ix: {li: (E[li][0][:, :, ix], E[li][1][:, :, ix]) for li in FULL}
        lg = {}
        for k in range(4):
            lg[f'none@o{k}'] = read1('lvb', x, k, QMP)
            if k == 0: PROBE['on'] = True; PROBE['p'] = {}; PROBE['s'] = {}; PROBE['kn'] = {}
            lg[f'own@o{k}'] = read1('lvb', x, k, mpS, Eo, {})
            if k == 0:
                PROBE['on'] = False
                for li in FULL:
                    p = PROBE['p'][li]; s = PROBE['s'][li]; kn = PROBE['kn'][li]; a, b = N0[li], N0[li] + GWS * ns
                    AT[li].append(dict(prefix=float(p[:a].sum()), slots=p[a:b].view(ns, GWS).sum(0).tolist(), question=float(p[b:].sum()), ns=ns, nq=int(len(p) - b),
                                       logit_prefix=float(s[:a].mean()), logit_slots=s[a:b].view(ns, GWS).mean(0).tolist(), logit_question=float(s[b:].mean()),
                                       kn_prefix=float(kn[:a].mean()), kn_slots=kn[a:b].view(ns, GWS).mean(0).tolist(), kn_question=float(kn[b:].mean())))
            lg[f'other@o{k}'] = read1('lvb', x, k, mpS, Ex, {})
            lg[f'own_soft8@o{k}'] = read1('lvb', x, k, mpS, sub(Eo, soft_i), {}); lg[f'other_soft8@o{k}'] = read1('lvb', x, k, mpS, sub(Ex, soft_i), {})
            lg[f'own_marks2@o{k}'] = read1('lvb', x, k, mpS, sub(Eo, mark_i), {}); lg[f'other_marks2@o{k}'] = read1('lvb', x, k, mpS, sub(Ex, mark_i), {})
        LG[it['id']] = lg
        for li in FULL:   # first evidence segment: own vs other-video segment per slot; LoRA on vs off
            Ka, Va = Ko[0][li]; Kb, Vb = Kx[0][li]; K0, V0 = Kf[li]
            SL[li].append(dict(k_norm=Ka[0].float().norm(dim=-1).mean(0).tolist(), v_norm=Va[0].float().norm(dim=-1).mean(0).tolist(),
                               k_cos_own_other=[cosv(Ka[0, :, r], Kb[0, :, r]) for r in range(GWS)], v_cos_own_other=[cosv(Va[0, :, r], Vb[0, :, r]) for r in range(GWS)],
                               k_cos_lora_on_off=[cosv(Ka[0, :, r], K0[0, :, r]) for r in range(GWS)], v_cos_lora_on_off=[cosv(Va[0, :, r], V0[0, :, r]) for r in range(GWS)],
                               v_rel_own_other=[float((Va[0, :, r].float() - Vb[0, :, r].float()).norm() / Va[0, :, r].float().norm()) for r in range(GWS)]))
        if qi % 4 == 0: print('part1 q', qi, round(time.time() - t1), 's', flush=True)
    ids = sorted(LG); cmp = {}
    for w in ('none', 'own', 'other'):
        d = [max(abs(a - b) for a, b in zip(LG[i][f'{w}@o{k}'], REF[i]['lg'][f'{w}@o{k}'])) for i in ids for k in range(4)]; fl = sum(int(np.argmax(LG[i][f'{w}@o{k}']) != np.argmax(REF[i]['lg'][f'{w}@o{k}'])) for i in ids for k in range(4))
        cmp[w] = dict(reads=len(d), max_abs_diff=max(d), mean_abs_diff=float(np.mean(d)), choice_differs=fl, right_avg_fp32=sum(avg_right(LG[i], w, REF[i]['gt']) for i in ids), right_avg_bf16_saved=sum(avg_right(REF[i]['lg'], w, REF[i]['gt']) for i in ids),
                      right_o0_fp32=sum(int(np.argmax(LG[i][f'{w}@o0'])) == REF[i]['gt'] for i in ids), right_o0_bf16_saved=sum(int(np.argmax(REF[i]['lg'][f'{w}@o0'])) == REF[i]['gt'] for i in ids))
    RES['part1_fp32_vs_bf16'] = dict(questions=len(ids), **cmp); print('PART1', json.dumps(RES['part1_fp32_vs_bf16']), flush=True)
    RES['part2_slot_ablation'] = {w: dict(right_avg=sum(avg_right(LG[i], w, REF[i]['gt']) for i in ids), right_o0=sum(int(np.argmax(LG[i][f'{w}@o0'])) == REF[i]['gt'] for i in ids)) for w in ('none', 'own', 'other', 'own_soft8', 'other_soft8', 'own_marks2', 'other_marks2')}
    RES['part2_slot_ablation']['questions'] = len(ids); print('PART2 ablation', json.dumps(RES['part2_slot_ablation']), flush=True)
    m = lambda L, k: np.mean([d[k] for d in L], 0).round(4).tolist()
    RES['part2_slots'] = {str(li): {k: m(SL[li], k) for k in SL[li][0]} for li in FULL}
    RES['part2_attention'] = {str(li): dict(prefix=float(np.mean([d['prefix'] for d in AT[li]])), question=float(np.mean([d['question'] for d in AT[li]])), slots=np.mean([d['slots'] for d in AT[li]], 0).round(4).tolist(),
                                            logit_prefix=float(np.mean([d['logit_prefix'] for d in AT[li]])), logit_question=float(np.mean([d['logit_question'] for d in AT[li]])), logit_slots=np.mean([d['logit_slots'] for d in AT[li]], 0).round(3).tolist(),
                                            kn_prefix=float(np.mean([d['kn_prefix'] for d in AT[li]])), kn_question=float(np.mean([d['kn_question'] for d in AT[li]])), kn_slots=np.mean([d['kn_slots'] for d in AT[li]], 0).round(3).tolist(),
                                            mean_ns=float(np.mean([d['ns'] for d in AT[li]])), mean_question_tokens=float(np.mean([d['nq'] for d in AT[li]]))) for li in FULL}
    for li in FULL: print('PART2 layer', li, 'slots', json.dumps(RES['part2_slots'][str(li)]), flush=True); print('PART2 layer', li, 'attention', json.dumps(RES['part2_attention'][str(li)]), flush=True)
    RES['part1_scores'] = {str(i): LG[i] for i in ids}; save()
except Exception: RES['part1_error'] = traceback.format_exc(); print(RES['part1_error'], flush=True); save()
# ================= part 3: many segments, merged vs unmerged, offline slots vs stream-like positions (ovo-121 Dft weights, as ovo-123)
try:
    load_lora('results/r121/Dft/final.pt'); OUT3 = []
    vids = sorted(VALL, key=lambda v: len(np.load(f'{TL}/{v}.npz')['tile'])); vids = [vids[0], vids[len(vids) // 2], vids[-1]]
    for v in vids:
        if time.time() > DEADLINE - 4 * 60: print('part 3 stopped by time guard before video', v, flush=True); break
        t1 = time.time(); W = np.load(f'{TL}/{v}.npz')['tile'].astype(np.float32); T = len(W); G = groups_for(T)
        with torch.no_grad(): soft = P1(torch.from_numpy(W).to(DEV))
        row = dict(video=v, T=T, groups=len(G), max_group=max(len(g) for g in G))
        for scheme, pos in (('offline_slots', [QMP + 1 + GWS * t for t in range(T)]), ('stream_like', [634 + 732 * t for t in range(T)])):
            Ks = [write_at(soft[t], pos[t], True) for t in range(T)]; KO = {li: (torch.cat([e[li][0] for e in Ks]), torch.cat([e[li][1] for e in Ks])) for li in FULL}; mp = (QMP + GWS * T) if scheme == 'offline_slots' else pos[-1] - 1
            Em = sec_mean({li: KO[li][0] for li in FULL}, {li: KO[li][1] for li in FULL}, G)[0]; Eu = {li: tuple(X.permute(1, 0, 2, 3).reshape(1, X.shape[1], -1, X.shape[-1]) for X in KO[li]) for li in FULL}
            st = {}
            for li in FULL:
                K = KO[li][0].float(); n_un = K.norm(dim=-1); big = [g for g in G if len(g) > 1]; r_plain, r_align = [], []
                for g in big:
                    mem = K[g]; plain = mem.mean(0)
                    Kf = mem.permute(1, 0, 2, 3).reshape(1, mem.shape[1], -1, mem.shape[-1]); delta = torch.tensor([pos[g[0]] - pos[t] for t in g for _ in range(GWS)])[None].expand(3, -1)
                    al = rot_keys(Kf, delta).view(mem.shape[1], len(g), GWS, -1).permute(1, 0, 2, 3).float().mean(0)
                    den = mem.norm(dim=-1).mean(0); r_plain.append((plain.norm(dim=-1) / den).mean(0)); r_align.append((al.norm(dim=-1) / den).mean(0))
                st[str(li)] = dict(key_norm_unmerged_by_slot=n_un.mean((0, 1)).round(decimals=3).tolist(), merged_over_member_norm_by_slot=torch.stack(r_plain).mean(0).round(decimals=4).tolist() if big else None,
                                   aligned_merge_over_member_norm_by_slot=torch.stack(r_align).mean(0).round(decimals=4).tolist() if big else None,
                                   key_cos_between_segments_by_slot=[round(float(torch.nn.functional.cosine_similarity(K[:-1, :, r].flatten(1), K[1:, :, r].flatten(1), dim=1).mean()), 4) for r in range(GWS)],
                                   value_cos_between_segments_by_slot=[round(float(torch.nn.functional.cosine_similarity(KO[li][1][:-1, :, r].float().flatten(1), KO[li][1][1:, :, r].float().flatten(1), dim=1).mean()), 4) for r in range(GWS)])
            att = collections.defaultdict(list); its = [it for it in LVBI if it['video'] == v][:4]
            for it in its:
                for nm, E in (('merged', Em), ('unmerged', Eu)):
                    PROBE['on'] = True; PROBE['p'] = {}; PROBE['s'] = {}; PROBE['kn'] = {}; read1('lvb', it['x'], 0, mp, E, {}); PROBE['on'] = False
                    for li in FULL:
                        p = PROBE['p'][li]; s = PROBE['s'][li]; a = N0[li]; nb = E[li][0].shape[2]; sec = p[a:a + nb].view(-1, GWS).sum(0); sl = s[a:a + nb].view(-1, GWS).mean(0)
                        att[(nm, li)].append([float(p[:a].sum()), float(sec[0]), float(sec[1:9].sum()), float(sec[9]), float(p[a + nb:].sum()), float(s[:a].mean()), float(sl[0]), float(sl[1:9].mean()), float(sl[9]), float(s[a + nb:].mean())])
            row[scheme] = dict(mp=int(mp), first_pos=int(pos[0]), last_pos=int(pos[-1]), stats=st, attention={f'{nm}:{li}': np.mean(vv, 0).round(4).tolist() for (nm, li), vv in att.items()}, questions=len(its))
        row['sec'] = round(time.time() - t1); OUT3.append(row); RES['part3_many_segments'] = OUT3; save(); print('PART3', json.dumps(row), flush=True)
except Exception: RES['part3_error'] = traceback.format_exc(); print(RES['part3_error'], flush=True); save()
RES['total_sec'] = round(time.time() - t00); save(); print('ALL_DONE', RES['total_sec'], flush=True)
