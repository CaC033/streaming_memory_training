"""ovo-142 (2026-11-17, no training): the ovo-131 key probe with the QUESTION QUERY taken from the question tokens instead of the answer position.
Built exactly like m131p.py (exec of m119.py with the write side B = results/r125/B2/final.pt projector + results/r126/L/final.pt K/V LoRA, and of
m119p.py), same training streams / 2,016 fit questions / 205 held-out selection questions / validation 209 / LVBench merged 51 groups 293,
same scorers, grids, seeds and P0/P1/P2/P3 definitions. Only change: the question query vector. Three variants run in this one job:
  last  the answer position (last prompt token) = ovo-131 unchanged (paired reference);
  Q     mean over the question-text tokens;  QO  mean over question + option tokens
(token classes from the tokenizer's character offsets of the same prompt string, as m138.py; asserted equal to ids_of).
Per token t, layer, query head: q_t = rope_t(q_norm(qh_t + W h_t / HRT)) with the token's OWN rotary cos/sin (m119p's answer-position query is
also taken after q_norm and RoPE at its own position), then the question query = mean_t q_t, scored against the frozen keys exactly as m119p
(dot product * scaling, mean or max over the group's 10 entries and the 8 heads, 6 layers summed with learned temperatures). Since the score
is linear in q, this equals the mean over tokens of the pre-softmax scores. HRT = RMS of the per-token h that W sees (per variant, per layer).
P2 under Q/QO uses the token-mean h (A is linear, = mean of A h_t), normalised by its own RMS. P0 / P3 do not use the query (re-run each variant).
Env: OUT142 (default results/r142), SMOKE=1 -> features + checks + one short P1 fit per variant, then exit.
Output: <OUT142>/<variant>/probe.json, probe_out.md, ranks.json; <OUT142>/tok_checks.json."""
import os, sys, hashlib, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT142 = os.environ.get('OUT142', 'results/r142'); SMOKE = os.environ.get('SMOKE', '0') == '1'
S119 = open(f'{HERE}/m119.py').read(); P119 = open(f'{HERE}/m119p.py').read()
OLD = "PROJW = load_ck('results/r118/L/final.pt')"
NEW = ("PROJ['P1'] = load_proj100(f'{B}/results/r125/B2/final.pt').eval(); PROJW = load_ck('results/r126/L/final.pt'); "
       "print('WRITE_SIDE projector B2 scale', float(PROJW.scale), 'proj_maxdiff_vs_B2', float(max((a.detach().float() - b.detach().float()).abs().max() "
       "for a, b in zip(PROJW.parameters(), load_proj100(f'{B}/results/r125/B2/final.pt').parameters()))), flush=True)")
assert S119.count(OLD) == 1; S142 = S119.replace(OLD, NEW)
EX = "exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())"
AR = "sys.argv = ['m119.py', '--mode', 'lib']"
assert P119.count(EX) == 1 and P119.count(AR) == 1, (P119.count(EX), P119.count(AR))
P = P119.replace(AR, f"sys.argv = ['m119.py', '--mode', 'lib', '--out', '{OUT142}']").replace(EX, "exec(compile(S142, f'{HERE}/m119.py', 'exec'), globals())")
# (1) token capture after each feature chunk (same forward that gives the answer-position features)
A1 = "                    COS[ci] = cs[ar, last].float(); SIN[ci] = sn[ar, last].float()\n"
assert P.count(A1) == 1; P = P.replace(A1, A1 + "            TOKCAP(ch, idl, SS)\n")
# (2) split before the scorer runs; the head (features, reconstruction check, scorer classes) runs once, the body once per variant
A2 = "LN = [3, 7, 11, 15, 19, 23]; ALL = list(range(nL))\n"
assert P.count(A2) == 1; HEAD, BODY = P.split(A2); BODY = A2 + BODY
print('M142 m119.py md5', hashlib.md5(S119.encode()).hexdigest(), 'm119p.py md5', hashlib.md5(P119.encode()).hexdigest(), 'smoke', SMOKE, 'out', OUT142, flush=True)

TOKDEF = r'''
INSTR142 = "\nAnswer with the option's letter from the given choices directly."
TOK = dict(h=[], qh=[], cos=[], sin=[], own=[]); TOKN = {}; TOKEX = {}
def tok_classes142(x, ids, SS):
    """0 = question text, 1 = options text (incl. the newline before 'A.'), 2 = other; by each token's character offsets (m138.tok_classes)."""
    LT = 'ABCDE' if SS == 'val' else 'ABCD'
    qt = x['question'] + '\n' + '\n'.join(f'{LT[i]}. {o}' for i, o in enumerate(x['options'])); s = '\n' + qt + INSTR142 + post_q
    enc = proc.tokenizer(s, add_special_tokens=False, return_offsets_mapping=True); assert enc['input_ids'] == list(ids), 'prompt mismatch'
    qa, qb, ob = 1, 1 + len(x['question']), 1 + len(qt)
    return [0 if (a < qb and b > qa) else (1 if qb <= a < ob else 2) for a, b in enc['offset_mapping']]
def TOKCAP(ch, idl, SS):
    bi, pi = [], []
    for b_, (i, t) in enumerate(zip(ch, idl)):
        cl = tok_classes142(QS[i]['x'], t, SS); q_ = [p for p, c in enumerate(cl) if c == 0]; o_ = [p for p, c in enumerate(cl) if c == 1]
        assert q_ and o_ and max(q_) < min(o_) and q_ == list(range(q_[0], q_[-1] + 1)) and o_ == list(range(o_[0], o_[-1] + 1)), (i, cl)
        if QS[i]['set'] not in TOKEX: TOKEX[QS[i]['set']] = dict(question=proc.tokenizer.decode([t[p] for p in q_]), options=proc.tokenizer.decode([t[p] for p in o_]), last=proc.tokenizer.decode([t[-1]]))
        TOKN[i] = (len(q_), len(o_)); sel = q_ + o_ + [len(t) - 1]; bi += [b_] * len(sel); pi += sel; TOK['own'] += [i] * len(sel)
    bi = torch.tensor(bi, device=DEV); pi = torch.tensor(pi, device=DEV); hs, qs_ = [], []
    for j, li in enumerate(FULL):
        h, (cos, sin) = HS[li]; hl = h[bi, pi]; hs.append(hl.to(torch.float16))
        qs_.append(torch.chunk(lm.layers[li].self_attn.q_proj(hl).view(len(pi), HQn, 2 * DH), 2, dim=-1)[0].to(torch.float16))
        if j == 0:
            cs = cos.expand(len(ch), -1, -1) if cos.shape[0] == 1 else cos; sn = sin.expand(len(ch), -1, -1) if sin.shape[0] == 1 else sin
            TOK['cos'].append(cs[bi, pi].float()); TOK['sin'].append(sn[bi, pi].float())
    TOK['h'].append(torch.stack(hs, 1)); TOK['qh'].append(torch.stack(qs_, 1))
'''
DRIVER = r'''
HT = torch.cat(TOK['h']); QHT = torch.cat(TOK['qh']); COST = torch.cat(TOK['cos']); SINT = torch.cat(TOK['sin']); OWNT = torch.tensor(TOK['own'], device=DEV); del TOK
NQT = torch.tensor([TOKN[i][0] for i in range(N)], device=DEV); NOT_ = torch.tensor([TOKN[i][1] for i in range(N)], device=DEV)
_cnt = torch.bincount(OWNT, minlength=N); assert bool((_cnt == NQT + NOT_ + 1).all())
# tokens were appended in feature-loop order (by set, then by chunk); STT = first stored row of each question
_first = torch.full((N,), -1, dtype=torch.long, device=DEV); _ar = torch.arange(len(OWNT), device=DEV)
STT = torch.zeros(N, dtype=torch.long, device=DEV).scatter_reduce_(0, OWNT, _ar, reduce='amin', include_self=False)
assert bool((OWNT[STT + _cnt - 1] == torch.arange(N, device=DEV)).all())
VSPAN = dict(Q=(lambda idx: (STT[idx], NQT[idx])), QO=(lambda idx: (STT[idx], NQT[idx] + NOT_[idx])), LT=(lambda idx: (STT[idx] + NQT[idx] + NOT_[idx], torch.ones_like(NQT[idx]))))
def trows(idx, var):
    st, ln = VSPAN[var](idx); own = torch.repeat_interleave(torch.arange(len(idx), device=DEV), ln); cs = torch.cumsum(ln, 0) - ln
    return st[own] + torch.arange(int(ln.sum()), device=DEV) - cs[own], own, ln
HRT = {}
for v_ in ('Q', 'QO', 'LT'):
    r_, _, _ = trows(torch.arange(N, device=DEV), v_); HRT[v_] = torch.stack([HT[r_, j].float().pow(2).mean().sqrt() for j in range(nL)])
def make_qvec_tok(var):
    def qvec_tok(idx, j, W=None):
        rows, own, ln = trows(idx, var); q = QHT[rows, j].float()
        if W is not None: q = q + ((HT[rows, j].float() / HRT[var][j]) @ W.t()).view(-1, HQn, DH)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + QEPS) * (1.0 + QW[j]); q = apply_rotary_pos_emb(q[:, :, None], q[:, :, None], COST[rows][:, None], SINT[rows][:, None])[0][:, :, 0]
        return torch.zeros(len(idx), HQn, DH, device=DEV).index_add_(0, own, q) / ln[:, None, None].float()
    return qvec_tok
def hmean(var):
    out = torch.zeros(N, nL, 2048, device=DEV)
    for a in range(0, N, 256):
        idx = torch.arange(a, min(N, a + 256), device=DEV); rows, own, ln = trows(idx, var); out[idx] = torch.zeros(len(idx), nL, 2048, device=DEV).index_add_(0, own, HT[rows].float()) / ln[:, None, None].float()
    return out.to(torch.float16)
# token-path checks: the token path restricted to the last token must reproduce the answer-position query, its h and its scores
with torch.no_grad():
    qv_lt = make_qvec_tok('LT'); allI = torch.arange(N, device=DEV); TC = dict()
    TC['last_token_query_maxabs_diff'] = max(float((qv_lt(allI[a:a + 256], j) - qvec(allI[a:a + 256], j)).abs().max()) for j in range(nL) for a in range(0, N, 256))
    TC['last_token_query_max_abs'] = max(float(qvec(allI[a:a + 256], j).abs().max()) for j in range(nL) for a in range(0, N, 256))
    TC['last_token_h_maxabs_diff'] = float((hmean('LT').float() - H.float()).abs().max())
    TC['last_token_scores_maxabs_diff'] = max(float((kscore(qv_lt(allI[a:a + 256], j), allI[a:a + 256], j, 'mean') - kscore(qvec(allI[a:a + 256], j), allI[a:a + 256], j, 'mean')).abs().max()) for j in range(nL) for a in range(0, N, 256))
    TC['tokens_stored'] = int(len(OWNT)); TC['reconstruction_check_max_prob_diff'] = OUT['reconstruction_check_max_prob_diff']; TC['HRT'] = {k: [round(float(x), 4) for x in v] for k, v in HRT.items()}; TC['HR_last'] = [round(float(x), 4) for x in HR]
    for s_ in ('fit', 'sel', 'val', 'lvb'): TC[f'question_tokens_mean_min_max_{s_}'] = [round(float(NQT[I[s_]].float().mean()), 1), int(NQT[I[s_]].min()), int(NQT[I[s_]].max())]; TC[f'option_tokens_mean_min_max_{s_}'] = [round(float(NOT_[I[s_]].float().mean()), 1), int(NOT_[I[s_]].min()), int(NOT_[I[s_]].max())]
    TC['examples'] = TOKEX
    print('P TOKCHECK', json.dumps(TC, ensure_ascii=False), round(el()), flush=True)
json.dump(TC, open(f'{R19}/tok_checks.json', 'w'), indent=1, ensure_ascii=False)
assert TC['last_token_query_maxabs_diff'] < 2e-2 * max(1.0, TC['last_token_query_max_abs']) and TC['reconstruction_check_max_prob_diff'] < 0.01, TC
ALL = list(range(nL)); R19_0 = R19; BASE = dict(OUT); H_LAST = H; HR_LAST = HR; QV_LAST = qvec
@torch.no_grad()
def ranks(m, idx):
    rk = []
    for a in range(0, len(idx), 256):
        ii = idx[a:a + 256]; lg = logits(m, ii); order = lg.argsort(-1, descending=True); hit = torch.gather(POS[ii], 1, order); rk.append(hit.float().argmax(1) + 1)
    return [int(x) for x in torch.cat(rk).tolist()]
for VAR in ('last', 'Q', 'QO'):
    R19 = f'{R19_0}/{VAR}'; os.makedirs(R19, exist_ok=True); ROWS = []; MD = []; OUT = dict(BASE, variant=VAR, job=JOB); T0 = time.time()
    if VAR == 'last': H = H_LAST; HR = HR_LAST; qvec = QV_LAST
    else: H = hmean(VAR); HR = H.float().pow(2).mean((0, 2)).sqrt(); qvec = make_qvec_tok(VAR); OUT['HRT'] = [round(float(x), 4) for x in HRT[VAR]]
    print('P VARIANT', VAR, flush=True)
    if SMOKE:
        t_ = time.time(); m_, hp_ = fit(lambda: P1(ALL, 'mean'), I['fit'], [1e-3], [0.1], epochs=5); report(f'SMOKE {VAR} P1 5 epochs', m_, hp_)
        print('P SMOKE_FIT_SEC', VAR, round(time.time() - t_, 1), 'maxmem_GB', round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True); continue
    exec(compile(BODY, f'{HERE}/m119p.py', 'exec'), globals())
    RK = dict(variant=VAR, qs={s_: [dict(i=int(i), stem=QS[int(i)]['stem'], ng=QS[int(i)]['ng'], npos=len(QS[int(i)]['pos'])) for i in I[s_].tolist()] for s_ in ('val', 'lvb')},
              P1=dict(val=ranks(m1, I['val']), lvb=ranks(m1, I['lvb'])), P2=dict(val=ranks(m2, I['val']), lvb=ranks(m2, I['lvb'])))
    json.dump(RK, open(f'{R19}/ranks.json', 'w')); print('P VARIANT_DONE', VAR, OUT['sec_total'], 'maxmem_GB', round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
print('ALL_DONE142', flush=True)
'''
HEAD = HEAD.replace("N = len(QS); H = torch.zeros(", TOKDEF + "N = len(QS); H = torch.zeros(", 1)
assert 'def TOKCAP' in HEAD
__file__ = f'{HERE}/m119p.py'
exec(compile(HEAD + DRIVER, f'{HERE}/m119p.py', 'exec'), globals())
