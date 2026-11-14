"""ovo-119 probe: can the evidence group be picked from the frozen written keys at all? (lead 2026-11-15, part of ovo-119.)
Features, no grad, original option order: for each question the last prompt token of the question-only read at the position after all segment
slots (= the gated structure with all gates 0, so the query side does not depend on the stream): h = the hidden state that q_proj receives in
each of the 6 full-attention layers, qh = the frozen query half of q_proj(h) per head, and the rotary cos / sin of that position. Keys = the
frozen written keys of every segment entry present (10 per group; write side = ovo-104 projector + ovo-118 arm L LoRA; written in batches here,
which differs from one-by-one writes at rounding level). Train = ovo-111's 400 training streams (questions whose evidence covers all groups are
skipped; 10% of the training videos are held out to choose learning rate / weight decay / epoch), test = validation 209 and LVBench merged 51.
Scorers s(question, group), cross-entropy over the groups present (positives = evidence group(s)):
 P0  position prior only: a learned score per relative-position bin (10 bins) - what can be had without looking at question or keys.
 P1  query side only, keys frozen: mean (or max) over the group's 10 entries and the 8 heads of rope(q_norm(qh + W h)) . k * scaling, W a full
     2048 x 2048 map per layer (zero at the start = the frozen query); per layer and all 6 layers summed (learned temperature per layer).
 P2  both sides free: (A h) . (B kbar), A and B linear into 256 dims, kbar = the group's mean key (2 key heads concatenated, 512 dims) or the
     10 entries concatenated (5,120 dims); per layer (mean keys) and all layers summed (both).
 P3  without Qwen: (A t) . (B w), t = WeMM question-text vector (results/r111/text; LVBench results/r101/r83v), w = the group's mean WeMM
     segment vector, both L2-normalised; and the plain cosine with no training.
Metrics: top-1 / top-3 (an evidence group among the first 1 / 3), mean reciprocal rank of the best-ranked evidence group, chance top-1 =
mean of (evidence groups / groups present). Uses m119.py as a library (--mode lib)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
T0 = time.time(); GM = 51; LIMIT = 15.0 * 60; OUT = dict(gpu=GPU, job=JOB); MD = []; nL = len(FULL)
def el(): return time.time() - T0
# ---------------- streams: keys per group (51, 10, NKV, d) and WeMM group vectors
SROW = {}; KSl = []; WGl = []; NG = []
def add_stream(name, W, G, KV):
    row = len(KSl); SROW[name] = row; ks = torch.zeros(nL, GM, GWS, NKV, DH, dtype=torch.bfloat16, device=DEV)
    for j, li in enumerate(FULL):
        K = KV[li] if all(len(g) == 1 for g in G) else None
        if K is None: E = sec_mean({l: KV_[0] for l, KV_ in KV_full.items()}, {l: KV_[1] for l, KV_ in KV_full.items()}, G)[0]; k = E[li][0][0].view(NKV, len(G), GWS, DH).permute(1, 2, 0, 3)
        else: k = K.view(NKV, len(G), GWS, DH).permute(1, 2, 0, 3)
        ks[j, :len(G)] = k
    wg = torch.zeros(GM, W.shape[1]); wg[:len(G)] = torch.stack([torch.from_numpy(W[g].astype(np.float32)).mean(0) for g in G]); KSl.append(ks); WGl.append(wg); NG.append(len(G)); return row
TS, SEC, items, info = train_data(); OUT['train_data'] = info; print('P DATA', json.dumps(info), round(el()), flush=True)
for si in sorted(SEC):
    T = TS[si]['nT']; add_stream(('tr', si), W_of(TS[si]), [[t] for t in range(T)], {li: SEC[si][li][0] for li in FULL})
del SEC; torch.cuda.empty_cache()
for t in sorted({it['video'] for it in VALI}):
    W = W_of(BYV[t]); KV_full = kv_batched(W, range(len(W))); add_stream(('val', t), W, [[u] for u in range(len(W))], {li: KV_full[li][0].permute(1, 0, 2, 3).reshape(NKV, -1, DH) for li in FULL})
LSP = {}
for v in VALL:
    z = np.load(f'{TL}/{v}.npz'); W = z['tile'].astype(np.float32); LSP[v] = (np.array(z['tiles'], float), {int(q): j for j, q in enumerate(z['qids'])}, z['tq'].astype(np.float32)); KV_full = kv_batched(W, range(len(W))); add_stream(('lvb', v), W, groups_for(len(W)), {li: None for li in FULL})
KS = torch.stack(KSl); WG = torch.stack(WGl).to(DEV); del KSl, WGl; print('P STREAMS', len(SROW), tuple(KS.shape), round(el()), flush=True)
# ---------------- questions
QS = []; TXT = {}
def tq_of(stem, qid):
    if stem not in TXT:
        f = f'{B}/results/r111/text/{stem}.npz'; TXT[stem] = None
        if os.path.exists(f): z = np.load(f); TXT[stem] = ({str(i): j for j, i in enumerate(z['ids'])}, z['tq'].astype(np.float32))
    t = TXT[stem]; return None if t is None or qid not in t[0] else t[1][t[0][qid]]
skip = collections.Counter() if 'collections' in globals() else __import__('collections').Counter()
for it in items:
    if len(it['ev']) >= it['nT']: skip['train_full'] += 1; continue
    QS.append(dict(set='tr', row=SROW[('tr', it['si'])], ng=it['nT'], pos=it['ev'], x=it['x'], mp=QMP + GWS * it['nT'], stem=it['x']['stem'], tq=tq_of(it['x']['stem'], it['id'])))
for it in VALI:
    T = BYV[it['video']]['nT']; pos = sorted(set(int(a) for a in it['segs']))
    if len(pos) >= T: skip['val_full'] += 1; continue
    QS.append(dict(set='val', row=SROW[('val', it['video'])], ng=T, pos=pos, x=it['x'], mp=QMP + GWS * T, stem=it.get('stem', it['video']), tq=tq_of(it['x']['stem'], it['id'])))
for it in LVBI:
    sp, qmap, tqv = LSP[it['video']]; T = len(sp); G = groups_for(T); ev = ev_of(it, dict(sp=sp)); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]
    if len(evg) >= len(G): skip['lvb_full'] += 1; continue
    QS.append(dict(set='lvb', row=SROW[('lvb', it['video'])], ng=len(G), pos=evg, x=it['x'], mp=QMP + GWS * T, stem=it['video'], tq=tqv[qmap[int(it['id'])]] if int(it['id']) in qmap else None))
N = len(QS); H = torch.zeros(N, nL, 2048, dtype=torch.float16, device=DEV); QH = torch.zeros(N, nL, HQn, DH, dtype=torch.float16, device=DEV); COS = None; SIN = None
with torch.no_grad():
    for S_ in ('tr', 'val', 'lvb'):
        ix = [i for i, q in enumerate(QS) if q['set'] == S_]; SS = 'lvb' if S_ == 'lvb' else 'val'
        for a in range(0, len(ix), 32):
            ch = ix[a:a + 32]; idl = [ids_of(SS, QS[i]['x'], 0) for i in ch]; readY(SS, idl, [QS[i]['mp'] for i in ch]); ar = torch.arange(len(ch), device=DEV); last = torch.tensor([len(t) - 1 for t in idl], device=DEV); ci = torch.tensor(ch, device=DEV)
            for j, li in enumerate(FULL):
                h, (cos, sin) = HS[li]; hl = h[ar, last]; H[ci, j] = hl.to(torch.float16); QH[ci, j] = torch.chunk(lm.layers[li].self_attn.q_proj(hl).view(len(ch), HQn, 2 * DH), 2, dim=-1)[0].to(torch.float16)
                if j == 0:
                    cs = cos.expand(len(ch), -1, -1) if cos.shape[0] == 1 else cos; sn = sin.expand(len(ch), -1, -1) if sin.shape[0] == 1 else sin
                    if COS is None: COS = torch.zeros(N, cs.shape[-1], device=DEV); SIN = torch.zeros(N, cs.shape[-1], device=DEV); print('P cos shape', tuple(cos.shape), flush=True)
                    COS[ci] = cs[ar, last].float(); SIN[ci] = sn[ar, last].float()
ROW = torch.tensor([q['row'] for q in QS], device=DEV); POS = torch.zeros(N, GM, dtype=torch.bool, device=DEV); VALID = torch.zeros(N, GM, dtype=torch.bool, device=DEV)
for i, q in enumerate(QS): POS[i, q['pos']] = True; VALID[i, :q['ng']] = True
HASTQ = torch.tensor([q['tq'] is not None for q in QS], device=DEV); TQ = torch.zeros(N, 2048, device=DEV)
for i, q in enumerate(QS):
    if q['tq'] is not None: TQ[i] = torch.from_numpy(q['tq'])
QW = torch.stack([lm.layers[li].self_attn.q_norm.weight.detach().float() for li in FULL]); QEPS = float(lm.layers[FULL[0]].self_attn.q_norm.eps); SCALE = float(lm.layers[FULL[0]].self_attn.scaling); HR = H.float().pow(2).mean((0, 2)).sqrt()
stems = sorted({q['stem'] for q in QS if q['set'] == 'tr'}); held = set(random.Random(119).sample(stems, max(1, len(stems) // 10)))
I = {k: torch.tensor(v, device=DEV) for k, v in dict(fit=[i for i, q in enumerate(QS) if q['set'] == 'tr' and q['stem'] not in held], sel=[i for i, q in enumerate(QS) if q['set'] == 'tr' and q['stem'] in held], val=[i for i, q in enumerate(QS) if q['set'] == 'val'], lvb=[i for i, q in enumerate(QS) if q['set'] == 'lvb']).items()}
OUT['n'] = {k: int(len(v)) for k, v in I.items()}; OUT['skipped_full_evidence'] = dict(skip); OUT['no_text_vector'] = {k: int((~HASTQ[v]).sum()) for k, v in I.items()}; OUT['sec_features'] = round(el(), 1); print('P FEATS', json.dumps(OUT['n']), json.dumps(OUT['skipped_full_evidence']), json.dumps(OUT['no_text_vector']), round(el()), flush=True)
def qvec(idx, j, W=None):
    q = QH[idx, j].float()
    if W is not None: q = q + ((H[idx, j].float() / HR[j]) @ W.t()).view(-1, HQn, DH)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + QEPS) * (1.0 + QW[j]); return apply_rotary_pos_emb(q[:, :, None], q[:, :, None], COS[idx][:, None], SIN[idx][:, None])[0][:, :, 0]
def kscore(q, idx, j, reduce):
    K = KS[ROW[idx], j].float(); sc = torch.einsum('bkrd,bgjkd->bkrgj', q.view(len(idx), NKV, HQn // NKV, DH), K) * SCALE; return sc.mean((1, 2, 4)) if reduce == 'mean' else sc.amax((1, 2, 4))
# check of the reconstruction: path-2 attention of the gated read (gates 0) vs softmax of the reconstructed scores over the entries present
with torch.no_grad():
    GP.data.zero_(); R9['qlora'] = False; md = 0.0
    for i in I['val'][:3].tolist():
        q = QS[i]; name = [k for k, v in SROW.items() if v == q['row']][0][1]; W_ = W_of(BYV[name]); KVs = kv_batched(W_, range(len(W_))); R9['probe'] = {}; gread('val', q['x'], 0, q['mp'], flat(KVs), 4); pr = R9['probe']; R9['probe'] = None
        for j, li in enumerate(FULL):
            qv = qvec(torch.tensor([i], device=DEV), j); K = KS[q['row'], j].float()[:q['ng']]; sc = torch.einsum('krd,gjkd->krgj', qv.view(NKV, HQn // NKV, DH), K) * SCALE; p = torch.softmax(sc.reshape(HQn, -1), -1).cpu(); md = max(md, float((p - pr[li]).abs().max()))
    OUT['reconstruction_check_max_prob_diff'] = md; print('P CHECK', md, flush=True)
# ---------------- scorers
class P0(nn.Module):
    def __init__(s): super().__init__(); s.b = nn.Parameter(torch.zeros(10))
    def forward(s, idx): ng = VALID[idx].sum(1, keepdim=True).float(); rel = (torch.arange(GM, device=DEV)[None].float() + 0.5) / ng; return s.b[(rel * 10).clamp(max=9).long().clamp(min=0)]
class P1(nn.Module):
    def __init__(s, layers, reduce='mean', train_w=True): super().__init__(); s.layers = layers; s.reduce = reduce; s.W = nn.Parameter(torch.zeros(len(layers), HQn * DH, 2048), requires_grad=train_w); s.tau = nn.Parameter(torch.zeros(len(layers)))
    def forward(s, idx): return sum(torch.exp(s.tau[a]) * kscore(qvec(idx, j, s.W[a]), idx, j, s.reduce) for a, j in enumerate(s.layers))
KR = KS.float().pow(2).mean().sqrt()
class P2(nn.Module):
    def __init__(s, layers, kind='mean'): super().__init__(); s.layers = layers; s.kind = kind; dk = NKV * DH * (1 if kind == 'mean' else GWS); s.A = nn.ModuleList([nn.Linear(2048, 256, bias=False) for _ in layers]); s.B = nn.ModuleList([nn.Linear(dk, 256, bias=False) for _ in layers])
    def forward(s, idx):
        tot = 0
        for a, j in enumerate(s.layers):
            K = KS[ROW[idx], j].float() / KR; kb = K.mean(2).reshape(len(idx), GM, -1) if s.kind == 'mean' else K.reshape(len(idx), GM, -1); tot = tot + torch.einsum('bd,bgd->bg', s.A[a](H[idx, j].float() / HR[j]), s.B[a](kb))
        return tot
WGn = F2.normalize(WG, dim=-1); TQn = F2.normalize(TQ, dim=-1)
class P3(nn.Module):
    def __init__(s): super().__init__(); s.A = nn.Linear(2048, 256, bias=False); s.B = nn.Linear(2048, 256, bias=False)
    def forward(s, idx): return torch.einsum('bd,bgd->bg', s.A(TQn[idx]), s.B(WGn[ROW[idx]]))
class P3cos(nn.Module):
    def forward(s, idx): return torch.einsum('bd,bgd->bg', TQn[idx], WGn[ROW[idx]])
def logits(m, idx): return m(idx).masked_fill(~VALID[idx], float('-inf'))
def loss_of(m, idx): lg = logits(m, idx); return (torch.logsumexp(lg, -1) - torch.logsumexp(lg.masked_fill(~POS[idx], float('-inf')), -1)).mean()
@torch.no_grad()
def metrics(m, idx, need_tq=False):
    if need_tq: idx = idx[HASTQ[idx]]
    rk = []
    for a in range(0, len(idx), 256):
        ii = idx[a:a + 256]; lg = logits(m, ii); order = lg.argsort(-1, descending=True); hit = torch.gather(POS[ii], 1, order); rk.append(hit.float().argmax(1) + 1)
    rk = torch.cat(rk).float(); return dict(n=int(len(idx)), top1=round(float((rk == 1).float().mean()), 4), top3=round(float((rk <= 3).float().mean()), 4), mrr=round(float((1 / rk).mean()), 4), chance=round(float((POS[idx].sum(1).float() / VALID[idx].sum(1).float()).mean()), 4))
def fit(make, tr, lrs, wds, epochs=30, bs=256, need_tq=False):
    if need_tq: tr = tr[HASTQ[tr]]
    best = None
    for lr in lrs:
        for wd in wds:
            torch.manual_seed(119); m = make().to(DEV); ps = [p for n_, p in m.named_parameters() if n_ != 'tau' and p.requires_grad]
            opt = torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=wd)] + ([dict(params=[m.tau], lr=1e-2, weight_decay=0.0)] if hasattr(m, 'tau') else [])); bst = (-1.0, None, 0)
            for ep in range(epochs):
                perm = tr[torch.randperm(len(tr), device=DEV)]
                for a in range(0, len(perm), bs): l = loss_of(m, perm[a:a + bs]); opt.zero_grad(set_to_none=True); l.backward(); opt.step()
                if (ep + 1) % 5 == 0:
                    v = metrics(m, I['sel'], need_tq)['mrr']
                    if v > bst[0]: bst = (v, {k: t.detach().clone() for k, t in m.state_dict().items()}, ep + 1)
            if best is None or bst[0] > best[0]: best = (bst[0], bst[1], dict(lr=lr, wd=wd, epochs=bst[2], final_train_loss=round(float(l), 4)))
    m = make().to(DEV); m.load_state_dict(best[1]); return m, best[2]
ROWS = []
def report(name, m, hp=None, need_tq=False):
    r = dict(name=name, hp=hp, **{k: metrics(m, I[k], need_tq) for k in ('fit', 'sel', 'val', 'lvb')}); ROWS.append(r); print('P ROW', json.dumps(r), round(el()), flush=True); return r
LN = [3, 7, 11, 15, 19, 23]; ALL = list(range(nL))
report('P1 冻结的查询（W = 0，不训练），6 层相加，组内取平均', P1(ALL, 'mean', False).to(DEV)); report('P1 冻结的查询（W = 0，不训练），6 层相加，组内取最大', P1(ALL, 'max', False).to(DEV))
m, hp = fit(P0, I['fit'], [1e-1], [0.0], epochs=20); report('P0 只用位置（不看问题也不看键）', m, hp)
m, hp = fit(P3, I['fit'], [1e-4, 1e-3], [0.0, 0.1], need_tq=True); report('P3 不经过 Qwen：WeMM 问题向量 × 组的 WeMM 向量，训练的双线性', m, hp, True); report('P3 WeMM 余弦（不训练）', P3cos().to(DEV), None, True)
m1, hp1 = fit(lambda: P1(ALL, 'mean'), I['fit'], [1e-5, 1e-4, 1e-3], [0.0, 0.1]); report('P1 查询侧满秩映射，键不动：6 层相加，组内取平均', m1, hp1)
m2, hp2 = fit(lambda: P2(ALL, 'mean'), I['fit'], [1e-4, 1e-3], [0.0, 0.1]); report('P2 两侧都可学：6 层相加，组的平均键（512 维）', m2, hp2)
m2c, hp2c = fit(lambda: P2(ALL, 'cat'), I['fit'], [1e-4, 1e-3], [0.0, 0.1]); report('P2 两侧都可学：6 层相加，10 个条目拼接（5,120 维）', m2c, hp2c)
OUT['rows_main_done_sec'] = round(el(), 1); SKIP = []
if el() < LIMIT - 150:
    m, hp = fit(lambda: P1(ALL, 'max'), I['fit'], [hp1['lr']], [hp1['wd']]); report('P1 查询侧满秩映射：6 层相加，组内取最大', m, hp)
else: SKIP.append('P1 max')
for j in ALL:
    if el() > LIMIT - 120: SKIP.append(f'per-layer {LN[j]}'); continue
    m, hp = fit(lambda: P1([j], 'mean'), I['fit'], [hp1['lr']], [hp1['wd']], epochs=20); report(f'P1 只用第 {LN[j]} 层', m, hp)
    m, hp = fit(lambda: P2([j], 'mean'), I['fit'], [hp2['lr']], [hp2['wd']], epochs=20); report(f'P2 只用第 {LN[j]} 层（平均键）', m, hp)
CURVE = []
for frac in (0.25, 0.5):
    if el() > LIMIT - 90: SKIP.append(f'curve {frac}'); continue
    fs = sorted({QS[i]['stem'] for i in I['fit'].tolist()}); keep = set(random.Random(7).sample(fs, int(len(fs) * frac))); sub = torch.tensor([i for i in I['fit'].tolist() if QS[i]['stem'] in keep], device=DEV)
    ma, _ = fit(lambda: P1(ALL, 'mean'), sub, [hp1['lr']], [hp1['wd']]); mb, _ = fit(lambda: P2(ALL, 'mean'), sub, [hp2['lr']], [hp2['wd']])
    CURVE.append(dict(frac=frac, n=int(len(sub)), P1=dict(fit=metrics(ma, sub), val=metrics(ma, I['val']), lvb=metrics(ma, I['lvb'])), P2=dict(fit=metrics(mb, sub), val=metrics(mb, I['val']), lvb=metrics(mb, I['lvb'])))); print('P CURVE', json.dumps(CURVE[-1]), round(el()), flush=True)
CURVE.append(dict(frac=1.0, n=int(len(I['fit'])), P1=dict(fit=metrics(m1, I['fit']), val=metrics(m1, I['val']), lvb=metrics(m1, I['lvb'])), P2=dict(fit=metrics(m2, I['fit']), val=metrics(m2, I['val']), lvb=metrics(m2, I['lvb']))))
OUT.update(rows=ROWS, curve=CURVE, skipped=SKIP, sec_total=round(el(), 1)); json.dump(OUT, open(f'{R19}/probe.json', 'w'), indent=1, ensure_ascii=False)
P_ = MD.append; fm = lambda d: f"{d['top1']:.3f} / {d['top3']:.3f} / {d['mrr']:.3f}"
P_('| 打分器 | 学习率 / 权重衰减 / 轮数 | 训练题（拟合用）前1 / 前3 / 平均倒数排名 | 训练视频里留出的题 | 验证 | LVBench 合并 51 组 |'); P_('|---|---|---|---|---|---|')
for r in ROWS: P_(f"| {r['name']} | {'–' if not r['hp'] else str(r['hp']['lr']) + ' / ' + str(r['hp']['wd']) + ' / ' + str(r['hp']['epochs'])} | {fm(r['fit'])} | {fm(r['sel'])} | {fm(r['val'])} | {fm(r['lvb'])} |")
r0 = ROWS[0]; P_(f"| 随机排序时的前 1 命中率（证据组数 ÷ 在场组数的平均）；题数 | – | {r0['fit']['chance']:.3f}；{r0['fit']['n']} 题 | {r0['sel']['chance']:.3f}；{r0['sel']['n']} 题 | {r0['val']['chance']:.3f}；{r0['val']['n']} 题 | {r0['lvb']['chance']:.3f}；{r0['lvb']['n']} 题 |")
P_(''); P_('| 用多少训练题 | P1（6 层相加）：训练 / 验证 / LVBench 的前 1 | P2（6 层相加，平均键）：训练 / 验证 / LVBench 的前 1 |'); P_('|---|---|---|')
for cv in CURVE: P_(f"| {int(cv['frac'] * 100)}%（{cv['n']} 题） | {cv['P1']['fit']['top1']:.3f} / {cv['P1']['val']['top1']:.3f} / {cv['P1']['lvb']['top1']:.3f} | {cv['P2']['fit']['top1']:.3f} / {cv['P2']['val']['top1']:.3f} / {cv['P2']['lvb']['top1']:.3f} |")
P_(''); P_(f"（作业 {JOB}，{GPU}，共 {OUT['sec_total']} 秒；因证据盖住全部组而跳过的题 {dict(skip)}；没有 WeMM 问题向量而不参加 P3 的题 {OUT['no_text_vector']}；查询重建核对：与带门读法第 2 路注意力的最大概率差 {OUT['reconstruction_check_max_prob_diff']:.4f}；因时间上限没跑的项 {SKIP}）")
open(f'{R19}/probe_out.md', 'w').write('\n'.join(MD) + '\n'); print('\n'.join(MD)); print('PROBE_DONE', flush=True)
