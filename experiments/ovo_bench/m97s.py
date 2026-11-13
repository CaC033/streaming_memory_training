"""ovo-97: ovo-85 student (m85s.py) with one change - the student read path. --path kvonly (default): the window entries' KV in the
8 full-attention layers only, DeltaNet/conv state reset to after-prefix (kvread.py, = ovo-96 level 2); --path refeed = ovo-85 (all 32 layers
see the soft tokens). Everything else (data, split, architecture, init, loss, steps, LR, batch, dev selection) as ovo-85.
--eval_ckpts '[[name, path], ...]': no training; held-out NExT-QA own/other under both read paths for each checkpoint.

Original ovo-85 docstring: ovo-85 student: WeMM window vector -> projector -> 8 soft tokens in frozen Qwen3.5-9B's input.
Loss = KL_desc (teacher top-64, teacher-forced description tokens) + l1 * hidden (1 - cos, 8 full-attention layer outputs, last suffix
token + question-token mean) + l2 * CE(answer, NExT-QA label) + l3 * InfoNCE (layer-15 output at the first <|vision_end|> after the
soft tokens, i.e. Qwen has read only the soft tokens, -> linear head -> vs the window's own WeMM vector, in-batch negatives).
Sequences: student desc = qpre + <vs> 8 soft <ve> + '\\n' + DESC + post + gen[:-1]; student QA = qpre + [<vs> 8 soft <ve>] per window + sid.
Runs (--runs json list): each {name, nwin, steps, lam:[l1,l2,l3], eval:'held'|'train'|..., save:bool}. Model loaded once per job."""
import os, sys, json, time, math, glob, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--runs', default='[]'); ap.add_argument('--outdir', default='results/r97/runs'); ap.add_argument('--path', default='kvonly'); ap.add_argument('--ckdir', default='results/r97/ckpt'); ap.add_argument('--eval_ckpts', default=''); ap.add_argument('--tdir', default='results/r85/teacher')
ap.add_argument('--wdir', default='results/r85/wemm'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--bd', type=int, default=8); ap.add_argument('--bq', type=int, default=16)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--eval_every', type=int, default=200); ap.add_argument('--seed', type=int, default=85)
a = ap.parse_args(); RUNS = json.load(open(a.runs)) if a.runs.endswith('.json') else json.loads(a.runs); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m80 import *                       # memc model/proc/lm/FULL/LET/VSTART/VEND/DEV + decode/mk_S/qtext/INSTR/TXT0
import torch.nn as nn, torch.nn.functional as Fn
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; os.chdir(B)
torch.manual_seed(a.seed); np.random.seed(a.seed)
SP = json.load(open('results/r85/split.json')); HELD, DEVV = SP['held'], SP['dev']
assert not (set(SP['train_order']) & set(HELD)) and not (set(SP['train_order']) & set(DEVV)) and not (set(HELD) & set(DEVV))
VV = {x['video']: x for x in json.load(open('results/r80/videos.json')) + json.load(open('results/r85/videos_val.json'))}
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
qpre, qpost = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split('@@Q@@')
PRE = proc.tokenizer.encode(qpre, add_special_tokens=False); DP = proc.tokenizer.encode('\n' + DESC + qpost, add_special_tokens=False)
M = 8; NL = len(FULL); D = 4096; PAD = proc.tokenizer.convert_tokens_to_ids('<|im_end|>'); LAY15 = FULL.index(15)
L5 = 'ABCDE'
from kvread import kv_lm, prefix_state
PST = prefix_state(PRE); PATH = {'p': a.path}
def READ(seqs, hid=True): return kv_lm(seqs, PST, PAD, len(PRE), hid) if PATH['p'] == 'kvonly' else run_lm(seqs, hid)
# ---------------- data
def load_teacher(tdir):
    QA, DS = {}, {}
    for f in sorted(glob.glob(f'{tdir}/qa_*.jsonl')):
        mm = np.memmap(f[:-6] + '.bin', dtype=np.float16, mode='r')
        for l in open(f):
            r = json.loads(l); n = len(r['keys']); o = r['off'] // 2; r['H'] = mm[o:o + n * 2 * NL * D].reshape(n, 2, NL, D); QA[r['video']] = r
    for f in sorted(glob.glob(f'{tdir}/desc_*.jsonl')):
        raw = np.memmap(f[:-6] + '.bin', dtype=np.uint8, mode='r')
        for l in open(f):
            r = json.loads(l); n = r['n']; o = r['off']
            r['ids'] = raw[o:o + n * 64 * 4].view(np.int32).reshape(n, 64); r['lp'] = raw[o + n * 64 * 4:o + n * 64 * 6].view(np.float16).reshape(n, 64)
            DS[(r['video'], tuple(r['win']))] = r
    return QA, DS
def load_wemm(wdir):
    WV, SEC = {}, {}
    for f in sorted(glob.glob(f'{wdir}/*.npz')):
        z = np.load(f)
        for v, w, x in zip(z['win_vid'], z['win'], z['wvec']): WV[(str(v), (int(w[0]), int(w[1])))] = x.astype(np.float32)
        sv = z['sec_vid']
        for v in set(sv.tolist()): SEC[str(v)] = z['sec'][sv == v].astype(np.float32)
    return WV, SEC
QA, DS = load_teacher(a.tdir); WV, SEC = load_wemm(a.wdir)
WINS = {}
for (v, w) in WV: WINS.setdefault(v, []).append(w)
for v in WINS: WINS[v].sort()
ok_v = [v for v in VV if v in QA and v in WINS and all((v, w) in DS for w in WINS[v])]
print('videos with full data', len(ok_v), 'of', len(VV), 'QA', len(QA), 'desc', len(DS), 'wins', len(WV), 'sec', len(SEC), flush=True)
VIS_RMS = float(np.mean([QA[v]['vis_rms'] for v in QA]))
MEANVEC = np.mean([WV[(v, w)] for v in SP['train_order'] if v in WINS for w in WINS[v]], 0).astype(np.float32)
SID = {}
def qinfo(v, j):
    if (v, j) not in SID:
        q = VV[v]['qs'][j]; head = '\n' + qtext(q); txt = head + INSTR + qpost
        enc = proc.tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True); nq = sum(1 for s, e in enc['offset_mapping'] if s < len(head))
        assert q['key'] == QA[v]['keys'][j] and nq == QA[v]['nq'][j], (v, j, nq, QA[v]['nq'][j]); SID[(v, j)] = (enc['input_ids'], nq)
    return SID[(v, j)]
# ---------------- model parts
class Proj(nn.Module):
    def __init__(s, hid=2048):
        super().__init__(); s.ln = nn.LayerNorm(D, elementwise_affine=False); s.l1 = nn.Linear(D, hid); s.l2 = nn.Linear(hid, M * D)
        s.gain = nn.Parameter(torch.ones(D)); s.drop = nn.Dropout(0.1)
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, M, D)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * VIS_RMS * s.gain).to(torch.bfloat16)
EMB = model.get_input_embeddings()
def run_lm(seqs, hid=True):
    """seqs: list of (ids list with -1 at soft slots, soft (n,D) bf16 or None). Right-padded batch, 1-D text positions."""
    Lm = max(len(s) for s, _ in seqs); ids = torch.full((len(seqs), Lm), PAD, dtype=torch.long, device=DEV)
    for i, (s, _) in enumerate(seqs): ids[i, :len(s)] = torch.tensor([max(t, 0) for t in s], device=DEV)
    E = EMB(ids)
    rows = [E[i] for i in range(len(seqs))]
    for i, (s, soft) in enumerate(seqs):
        if soft is not None:
            pos = torch.tensor([k for k, t in enumerate(s) if t < 0], device=DEV); assert len(pos) == soft.shape[0]
            r = rows[i].clone(); r[pos] = soft; rows[i] = r
    E = torch.stack(rows); p = torch.arange(Lm, device=DEV).view(1, 1, -1).expand(3, len(seqs), -1)
    return lm(inputs_embeds=E, position_ids=p, use_cache=False, output_hidden_states=hid)
def blocks(soft_list):
    ids = list(PRE); n = 0
    for s in soft_list: ids += [VSTART] + [-1] * s.shape[0] + [VEND]; n += s.shape[0]
    return ids
def desc_seq(soft, r):
    ids = blocks([soft]) + DP + r['gen'][:-1]; t0 = len(blocks([soft])) + len(DP) - 1
    return ids, t0, len(PRE) + 1 + soft.shape[0]          # (ids, first prediction position, position of <|vision_end|>)
def qa_seq(softs, v, j):
    sid, nq = qinfo(v, j); pre = blocks(softs); return pre + sid, len(pre), nq, (len(PRE) + 1 + softs[0].shape[0] if softs else None)
def letter(hn): g = model.lm_head(hn).float(); return torch.stack([torch.logsumexp(g[..., LET[L]], -1) for L in L5], -1)
def desc_terms(out, metas, recs):
    """per-sequence mean token KL(teacher top-64 renorm || student) and top-1 agreement."""
    kl, ag = [], []
    for i, ((ids, t0, _), r) in enumerate(zip(metas, recs)):
        n = r['n']; h = out.last_hidden_state[i, t0:t0 + n]; lq = torch.log_softmax(model.lm_head(h).float(), -1)
        tid = torch.from_numpy(np.asarray(r['ids'][:n], dtype=np.int64)).to(DEV); tlp = torch.from_numpy(np.asarray(r['lp'][:n], dtype=np.float32)).to(DEV)
        pt = torch.softmax(tlp, -1); kl.append((pt * (torch.log_softmax(tlp, -1) - lq.gather(1, tid))).sum(-1).mean()); ag.append((lq.argmax(-1) == tid[:, 0]).float().mean())
    return torch.stack(kl), torch.stack(ag)
def qa_terms(out, metas, keys):
    sc, hl = [], []
    for i, ((ids, s0, nq, _), (v, j)) in enumerate(zip(metas, keys)):
        L = len(ids); sc.append(letter(out.last_hidden_state[i, L - 1]))
        hs = [out.hidden_states[li + 1][i] for li in FULL]
        hst = torch.stack([torch.stack([h[L - 1] for h in hs]), torch.stack([h[s0:s0 + nq].float().mean(0).to(h.dtype) for h in hs])]).float()
        T = torch.from_numpy(np.asarray(QA[v]['H'][j], dtype=np.float32)).to(DEV); hl.append((1 - Fn.cosine_similarity(hst, T, dim=-1)).mean())
    return torch.stack(sc), torch.stack(hl)
def pooled(out, i, pos): return out.hidden_states[15 + 1][i, pos].float()
def tens(x): return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(DEV)
# ---------------- training
def items_for(vids):
    W = [(v, w) for v in vids for w in WINS[v]]; Q = [(v, j) for v in vids for j in range(len(VV[v]['qs']))]; return W, Q
def subset(n):
    out, c = [], 0
    for v in SP['train_order']:
        if v not in ok_v: continue
        if c >= n: break
        out.append(v); c += len(WINS[v])
    return out
def softs_of(proj, v, mode='own', other=None):
    if mode == 'own': X = [WV[(v, w)] for w in WINS[v]]
    elif mode == 'other': X = [WV[(other, w)] for w in WINS[other]]
    elif mode == 'secavg': X = [SEC[v][w[0]:w[1]].mean(0) for w in WINS[v]]
    elif mode == 'meanvec': X = [MEANVEC for w in WINS[v]]
    s = proj(tens(np.stack(X))); return [s[k] for k in range(s.shape[0])]
def step_loss(proj, head, Wb, Qb, lam):
    l1, l2, l3 = lam
    dm, dr, ds_ = [], [], []
    S = proj(tens(np.stack([WV[x] for x in Wb])))
    for k, (v, w) in enumerate(Wb): r = DS[(v, w)]; dm.append(desc_seq(S[k], r)); dr.append(r); ds_.append((dm[-1][0], S[k]))
    od = READ(ds_); kl, ag = desc_terms(od, dm, dr)
    pv = [pooled(od, i, dm[i][2]) for i in range(len(Wb))]; tv = [WV[x] for x in Wb]; wid = list(Wb)
    qm, qs_ = [], []
    for (v, j) in Qb:
        sl = softs_of(proj, v); m = qa_seq(sl, v, j); qm.append(m); qs_.append((m[0], torch.cat(sl)))
    oq = READ(qs_); sc, hl = qa_terms(oq, qm, Qb)
    gt = torch.tensor([VV[v]['qs'][j]['answer'] for v, j in Qb], device=DEV); ce = Fn.cross_entropy(sc, gt)
    for i, (v, j) in enumerate(Qb): pv.append(pooled(oq, i, qm[i][3])); tv.append(WV[(v, WINS[v][0])]); wid.append((v, WINS[v][0]))
    P = Fn.normalize(head(torch.stack(pv)), dim=-1); Tt = Fn.normalize(tens(np.stack(tv)), dim=-1); lg = P @ Tt.T / 0.07
    same = torch.tensor([[x == y for y in wid] for x in wid], device=DEV); lg = lg.masked_fill(same & ~torch.eye(len(wid), dtype=torch.bool, device=DEV), float('-inf'))
    nce = Fn.cross_entropy(lg, torch.arange(len(wid), device=DEV))
    loss = kl.mean() + l1 * hl.mean() + l2 * ce + l3 * nce
    return loss, dict(kl=float(kl.mean()), ag=float(ag.mean()), hid=float(hl.mean()), ce=float(ce), nce=float(nce), acc=float((sc.argmax(-1) == gt).float().mean()))
# ---------------- evaluation
@torch.no_grad()
def eval_qa(proj, vids, modes, perq=None, bs=24):
    rng = np.random.default_rng(85); perm = list(vids)
    while True:
        rng.shuffle(perm)
        if all(x != y for x, y in zip(vids, perm)) or len(vids) < 2: break
    other = dict(zip(vids, perm)); res = {}
    keys = [(v, j) for v in vids for j in range(len(VV[v]['qs']))]
    for mode in modes:
        S_ = []
        for i0 in range(0, len(keys), bs):
            kb = keys[i0:i0 + bs]; ms, ss = [], []
            for v, j in kb:
                if mode == 'empty': sl = [torch.zeros(0, D, dtype=torch.bfloat16, device=DEV) for _ in WINS[v]]
                else: sl = softs_of(proj, v, mode, other.get(v))
                m = qa_seq(sl, v, j); ms.append(m); ss.append((m[0], torch.cat(sl) if sum(x.shape[0] for x in sl) else None))
            out = READ(ss); sc, hl = qa_terms(out, ms, kb); S_ += [(sc[i].cpu().tolist(), float(hl[i])) for i in range(len(kb))]
        res[mode] = S_
    rows = []
    for n, (v, j) in enumerate(keys):
        r = QA[v]; rows.append(dict(video=v, key=r['keys'][j], type=r['type'][j], gt=r['gt'][j], teacher=r['teacher'][j], qonly=r['qonly'][j], **{m: res[m][n][0] for m in modes}, **{m + '_hid': round(res[m][n][1], 5) for m in modes}))
    if perq: open(perq, 'w').write(''.join(json.dumps(x) + '\n' for x in rows))
    summ = {}
    for m in modes + ['teacher', 'qonly']:
        acc = np.mean([np.argmax(x[m]) == x['gt'] for x in rows]); agt = np.mean([np.argmax(x[m]) == np.argmax(x['teacher']) for x in rows])
        sr_tw = sum(np.argmax(x[m]) == x['gt'] and np.argmax(x['teacher']) != x['gt'] for x in rows); tr_sw = sum(np.argmax(x[m]) != x['gt'] and np.argmax(x['teacher']) == x['gt'] for x in rows)
        def kl_(x):
            pt = np.exp(np.array(x['teacher']) - np.logaddexp.reduce(x['teacher'])); lq = np.array(x[m]) - np.logaddexp.reduce(x[m]); return float((pt * (np.log(pt + 1e-12) - lq)).sum())
        summ[m] = dict(n=len(rows), right=int(sum(np.argmax(x[m]) == x['gt'] for x in rows)), acc=round(float(acc), 4), agree_teacher=round(float(agt), 4),
                       right_teacher_wrong=int(sr_tw), wrong_teacher_right=int(tr_sw), kl_teacher=round(float(np.mean([kl_(x) for x in rows])), 4),
                       hid=(round(float(np.mean([x[m + '_hid'] for x in rows])), 4) if m in modes else None))
    return summ
@torch.no_grad()
def eval_desc(proj, head, vids, modes, bs=8):
    W = [(v, w) for v in vids for w in WINS[v]]; rng = np.random.default_rng(86); pv = list(vids)
    while True:   # video-level derangement (review fix): 'other' windows always come from a different video
        rng.shuffle(pv)
        if all(x != y for x, y in zip(vids, pv)): break
    ov = dict(zip(vids, pv)); perm = [W.index((ov[v], WINS[ov[v]][min(k, len(WINS[ov[v]]) - 1)])) for v in vids for k, w in enumerate(WINS[v])]
    out_ = {}; P = []
    for mode in modes:
        kls, ags = [], []
        for i0 in range(0, len(W), bs):
            wb = W[i0:i0 + bs]
            if mode == 'own': X = [WV[x] for x in wb]
            elif mode == 'other': X = [WV[W[perm[i0 + k]]] for k in range(len(wb))]
            elif mode == 'meanvec': X = [MEANVEC for _ in wb]
            elif mode == 'secavg': X = [SEC[v][w[0]:w[1]].mean(0) for v, w in wb]
            S = proj(tens(np.stack(X))); ms = [desc_seq(S[k], DS[x]) for k, x in enumerate(wb)]
            o = READ([(m[0], S[k]) for k, m in enumerate(ms)]); kl, ag = desc_terms(o, ms, [DS[x] for x in wb]); kls += kl.tolist(); ags += ag.tolist()
            if mode == 'own': P += [pooled(o, k, ms[k][2]) for k in range(len(wb))]
        out_[mode] = dict(n=len(W), kl=round(float(np.mean(kls)), 4), top1_agree=round(float(np.mean(ags)), 4))
    Pp = Fn.normalize(head(torch.stack(P)), dim=-1); Tt = Fn.normalize(tens(np.stack([WV[x] for x in W])), dim=-1)
    out_['retrieval_top1'] = round(float(((Pp @ Tt.T).argmax(-1) == torch.arange(len(W), device=DEV)).float().mean()), 4); out_['retrieval_n'] = len(W)
    return out_
# ---------------- smoke checks
def teacher_format_check():
    """the student loss code applied to the teacher's own input (real frames, mrope positions) must reproduce stored teacher numbers."""
    v = next(v for v in ok_v if len(WINS[v]) >= 2); x = VV[v]; Fr, nC = decode(x); w = WINS[v][0]; r = DS[(v, w)]; nk = w[1] - w[0]
    c = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nk + [{'type': 'text', 'text': '@@Q@@'}]
    pre, post = proc.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nk + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nk + 1) / 2.0, video_backend='decord') for k in range(nk)]
    inp = dict(proc(text=[pre + '\n' + DESC + post], videos=[np.ascontiguousarray(Fr[2 * (w[0] + k):2 * (w[0] + k) + 2]) for k in range(nk)], video_metadata=metas,
                    do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    ids = torch.cat([inp['input_ids'][0], torch.tensor(r['gen'][:-1])]).to(DEV)[None]; mt = torch.cat([inp['mm_token_type_ids'][0], torch.zeros(len(r['gen']) - 1, dtype=inp['mm_token_type_ids'].dtype)]).to(DEV)[None]
    with torch.no_grad():
        pos, _ = model.model.get_rope_index(ids, mt, None, inp['video_grid_thw'].to(DEV), attention_mask=torch.ones_like(ids))
        E = EMB(ids); vf = torch.cat(list(model.model.get_video_features(inp['pixel_values_videos'].to(DEV, torch.bfloat16), inp['video_grid_thw'].to(DEV), return_dict=True).pooler_output)).to(E.dtype)
        E[0, ids[0] == VTOK] = vf
        o = lm(inputs_embeds=E, position_ids=pos, use_cache=False); t0 = inp['input_ids'].shape[1] - 1
        assert inp['input_ids'][0, -len(DP):].tolist() == DP, 'desc prompt tokens differ between teacher and student'
        kl, ag = desc_terms(o, [(None, t0, None)], [r])
    print('CHECK teacher-format desc via student loss code: KL', float(kl[0]), 'top1 agree', float(ag[0]), '(expect ~0 / ~1)', flush=True)
    # QA: whole video teacher input through student QA extraction
    S = mk_S(Fr, nC)
    assert S['post'] == qpost, (S['post'], qpost)
    for i in range(0, nC, BLOCK): visb(S, list(range(i, min(i + BLOCK, nC))))
    j = 0; sid, nq = qinfo(v, j); N = S['spans'][-1][1]
    with torch.no_grad():
        E = EMB(S['ids'][:N][None]); m_ = S['ids'][:N] == VTOK; E[0, m_] = torch.cat([S['VC'][k] for k in range(nC)])
        mp = maxpos(S, nC - 1); Es = torch.cat([E, EMB(torch.tensor(sid, device=DEV)[None])], 1)
        ps = torch.cat([S['pos'][:, :, :N], (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)], 2)
        o = lm(inputs_embeds=Es, position_ids=ps, use_cache=False, output_hidden_states=True)
        sc, hl = qa_terms(o, [(list(range(N + len(sid))), N, nq, None)], [(v, j)])
    print('CHECK teacher-format QA via student code: letter max|d| vs stored', float((sc[0].cpu() - torch.tensor(QA[v]['teacher'][j])).abs().max()), '1-cos hidden', float(hl[0]), flush=True)
def batch_check(proj):
    v = ok_v[0]; sl = softs_of(proj, v); m1 = qa_seq(sl, v, 0); m2 = qa_seq(sl, v, 1 if len(VV[v]['qs']) > 1 else 0)
    with torch.no_grad():
        ob = run_lm([(m1[0], torch.cat(sl)), (m2[0] + [PAD] * 0, torch.cat(sl)), (m1[0][:len(PRE)] + [VSTART, VEND] + m1[0][-5:], None)])
        o1 = run_lm([(m1[0], torch.cat(sl))]); s_b, _ = qa_terms(ob, [m1], [(v, 0)]); s_1, _ = qa_terms(o1, [m1], [(v, 0)])
    print('CHECK batch(padded) vs single letter max|d|', float((s_b - s_1).abs().max()), flush=True)
    with torch.no_grad():   # KV-only path: batched groups vs single; no-window sequence vs plain forward; KV-only differs from re-feed
        PATH['p'] = 'kvonly'; v2 = next(x for x in ok_v if len(WINS[x]) != len(WINS[v])); sl2 = softs_of(proj, v2); m3 = qa_seq(sl2, v2, 0)
        ob = READ([(m1[0], torch.cat(sl)), (m3[0], torch.cat(sl2)), (m2[0], torch.cat(sl))]); s_b, _ = qa_terms(ob, [m1, m3, m2], [(v, 0), (v2, 0), (v, 1 if len(VV[v]['qs']) > 1 else 0)])
        s_1 = torch.cat([qa_terms(READ([(mm[0], torch.cat(ss))]), [mm], [kk])[0] for mm, ss, kk in ((m1, sl, (v, 0)), (m3, sl2, (v2, 0)), (m2, sl, (v, 1 if len(VV[v]['qs']) > 1 else 0)))])
        print('CHECK kvonly batched (two window counts) vs single letter max|d|', float((s_b - s_1).abs().max()), flush=True)
        e = PRE + qinfo(v, 0)[0]; a_ = kv_lm([(e, None)], PST, PAD, len(PRE)); b_ = run_lm([(e, None)])
        print('CHECK kvonly with no windows vs plain forward, last hidden max|d|', float((a_.last_hidden_state[0, -1] - b_.last_hidden_state[0, -1]).abs().max()), 'letter max|d|', float((letter(a_.last_hidden_state[0, -1]) - letter(b_.last_hidden_state[0, -1])).abs().max()), flush=True)
        PATH['p'] = 'refeed'; s_r, _ = qa_terms(READ([(m1[0], torch.cat(sl))]), [m1], [(v, 0)]); PATH['p'] = a.path
        print('CHECK kvonly vs refeed letter max|d| (should be clearly > 0)', float((s_1[:1] - s_r).abs().max()), flush=True)
# ---------------- main
os.makedirs(a.outdir, exist_ok=True); os.makedirs(a.ckdir, exist_ok=True)
held_v = [v for v in HELD if v in ok_v]; dev_v = [v for v in DEVV if v in ok_v]
print('held', len(held_v), 'dev', len(dev_v), 'vis_rms', VIS_RMS, 'path', a.path, flush=True)
if a.eval_ckpts:
    for name, ck in (json.load(open(a.eval_ckpts)) if a.eval_ckpts.endswith('.json') else json.loads(a.eval_ckpts)):
        sd = torch.load(ck, map_location=DEV); proj = Proj().to(DEV); proj.load_state_dict({k: v.float() for k, v in sd.items() if not k.startswith('head.') and k != 'VIS_RMS'}); proj.eval()
        for pth in ('refeed', 'kvonly'):
            PATH['p'] = pth; t0 = time.time(); r_ = eval_qa(proj, held_v, ['own', 'other'], perq=f'{a.outdir}/eval_{name}_{pth}_held_perq.jsonl')
            print('EVAL', name, pth, json.dumps(r_), round((time.time() - t0) / 60, 1), 'min', flush=True)
            json.dump(r_, open(f'{a.outdir}/eval_{name}_{pth}.json', 'w'))
    print('ALL_DONE', flush=True); sys.exit(0)
if a.smoke: teacher_format_check()
for cfg in RUNS:
    name = cfg['name']; t0 = time.time(); torch.manual_seed(a.seed)
    if os.path.exists(f'{a.outdir}/{name}.json') and not a.smoke: print('skip done', name); continue
    tv = subset(cfg['nwin']); TW, TQ = items_for(tv)
    proj = Proj().to(DEV); head = nn.Linear(D, D).to(DEV)
    opt = torch.optim.AdamW(list(proj.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=0.01)
    steps = cfg['steps']; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    if a.smoke: batch_check(proj)
    rng = np.random.default_rng(a.seed); log = []; best = (-1, None, None); wi = qi = 0
    wo = rng.permutation(len(TW)); qo = rng.permutation(len(TQ))
    print(name, 'train videos', len(tv), 'windows', len(TW), 'questions', len(TQ), 'steps', steps, 'lam', cfg['lam'], flush=True)
    for s in range(steps):
        proj.train(); Wb, Qb = [], []
        for _ in range(a.bd):
            if wi == len(wo): wo = rng.permutation(len(TW)); wi = 0
            Wb.append(TW[wo[wi]]); wi += 1
        for _ in range(a.bq):
            if qi == len(qo): qo = rng.permutation(len(TQ)); qi = 0
            Qb.append(TQ[qo[qi]]); qi += 1
        ts = time.time(); loss, st = step_loss(proj, head, Wb, Qb, cfg['lam']); opt.zero_grad(); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + list(head.parameters()), 1.0)); opt.step(); sch.step()
        st.update(step=s, loss=float(loss), gn=round(gn, 4), sec=round(time.time() - ts, 2)); log.append(st)
        if s % 20 == 0 or a.smoke: print(name, json.dumps(st), 'peakGB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), flush=True)
        if a.smoke and s == 0:
            gq = sum(p.grad is not None for p in model.parameters()); print('CHECK Qwen params with grad', gq, 'proj grad norm', gn, flush=True)
        if a.smoke and s + 1 >= a.smoke: break
        if (s + 1) % a.eval_every == 0 or s + 1 == steps:
            proj.eval(); d = eval_qa(proj, dev_v, ['own'])['own']; print(name, 'dev at', s + 1, d, flush=True); log[-1]['dev'] = d
            if d['right'] > best[0]: best = (d['right'], s + 1, {k: v.detach().clone() for k, v in list(proj.state_dict().items()) + [('head.' + k, v) for k, v in head.state_dict().items()]})
    if a.smoke: print('SMOKE_DONE', name, flush=True); continue
    sd = best[2]; proj.load_state_dict({k: v for k, v in sd.items() if not k.startswith('head.')}); head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('head.')}); proj.eval()
    R_ = dict(cfg=cfg, best_step=best[1], train_videos=len(tv), train_windows=len(TW), train_q=len(TQ), log=log, minutes=None)
    for ev in cfg.get('eval', ['held']):
        if ev == 'held':
            R_['held_qa'] = eval_qa(proj, held_v, cfg.get('modes', ['own', 'other', 'secavg', 'meanvec', 'empty']), perq=f'{a.outdir}/{name}_held_perq.jsonl')
            R_['held_desc'] = eval_desc(proj, head, held_v, cfg.get('dmodes', ['own', 'other', 'meanvec', 'secavg']))
        elif ev == 'train':
            R_['train_qa'] = eval_qa(proj, tv, ['own', 'other', 'empty']); R_['train_desc'] = eval_desc(proj, head, tv, ['own', 'other'])
        elif ev == 'dev':
            R_['dev_qa'] = eval_qa(proj, dev_v, ['own', 'other', 'empty']); R_['dev_desc'] = eval_desc(proj, head, dev_v, ['own', 'other'])
        print(name, ev, json.dumps({k: v for k, v in R_.items() if k.startswith(ev)}), flush=True)
    R_['minutes'] = round((time.time() - t0) / 60, 1)
    if cfg.get('save'): torch.save({k: v.to(torch.bfloat16) for k, v in sd.items()} | {'VIS_RMS': torch.tensor(VIS_RMS)}, f'{a.ckdir}/{name}.pt')
    json.dump(R_, open(f'{a.outdir}/{name}.json', 'w')); print('RUN_DONE', name, R_['minutes'], flush=True)
print('ALL_DONE', flush=True)
