"""ovo-125 data step 2 (CPU): 16 candidate sentences per segment and the WeMM teacher. Inputs: results/r125/segs.json, sents.json (m125prep.py),
wemm_text_part<p>of2.npy (m125w.py), segment vectors results/r104/tiles. All cosines are between unit-normalised WeMM vectors.
Candidates of segment i (source video v; in this order, no sentence twice):
 own (type 0): its up-to-4 own-description sentences;
 hard (1): from the other-source-video segments with the highest WeMM vector cosine to segment i (descending; training segments draw only from
   training videos, held-out segments from any other video), one sentence per neighbour segment = that segment's own sentence with the highest
   cosine to segment i's vector among those NOT excluded; 4 of them;
 same video (2): 2 sentences from segments of the same source video at least 2 segments away whose vector cosine with segment i is below 0.5
   (dissimilar by WeMM), random order, one sentence each, not a sentence that occurs in segment i's description;
 random (3): 2 sentences of random other-video segments;
 VideoMarathon (4): 4 random option statements of training questions about other videos;
 if a kind is short (few own sentences, no dissimilar same-video segment), the set is filled to 16 with further hard sentences, then random ones.
Exclusion ("WeMM rates it as matching about as well as the own segment"): a hard or same-video sentence s is excluded when
 cos(text s, vector i) >= mean over segment i's own sentences of cos(text, vector i) - 0.05.
Teacher: p_i = softmax(cos(text, vector i) / tau_t) over the 16; tau_t = the value at which the MEDIAN over training segments of the teacher's
top-1 probability is 0.5 (bisection). Segments without an own sentence get no ranking loss. -> results/r125/cands.npz, cands.json"""
import json, os, random, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; OD = f'{B}/results/r125'; MARGIN = 0.05; SAMEV = 0.5; K = 16
D = json.load(open(f'{OD}/segs.json')); SEG = D['segs']; SE = json.load(open(f'{OD}/sents.json')); N = len(SEG); E = np.zeros((len(SE), 2048), np.float32)
for p in (0, 1): E[p::2] = np.load(f'{OD}/wemm_text_part{p}of2.npy')
E /= np.linalg.norm(E, axis=1, keepdims=True); TW = {}
def vec(x):
    if x['stream'] not in TW: TW[x['stream']] = np.load(f"{B}/results/r104/tiles/{x['stream']}.npz")['tile'].astype(np.float32)
    return TW[x['stream']][x['t']]
W = np.stack([vec(x) for x in SEG]); W /= np.linalg.norm(W, axis=1, keepdims=True); vid = np.array([x['video'] for x in SEG]); tr = np.array([x['split'] == 'train' for x in SEG]); a_ = np.array([x['a'] for x in SEG])
VMT = [i for i, s in enumerate(SE) if s['kind'] == 'vmt']; byv = collections.defaultdict(list)
for i, v in enumerate(vid): byv[v].append(i)
C = np.zeros((N, K), np.int32); T = np.zeros((N, K), np.int8); CS = np.zeros((N, K), np.float32); RK = np.zeros(N, bool); st = collections.Counter(); own_cos, hard_cos = [], []
for i, x in enumerate(SEG):
    own = list(x['own']); rng = random.Random(125 * 1000003 + i)
    if not own: st['no_own_sentence'] += 1; continue
    RK[i] = True; wi = W[i]; co = E[own] @ wi; thr = float(co.mean()) - MARGIN; used = set(own); cand = [(s, 0) for s in own]; own_cos.append(float(co.mean()))
    cs = W @ wi; ok = (vid != x['video']) & (tr | (not tr[i])); cs_m = np.where(ok, cs, -2.0); nb = np.argsort(-cs_m)[:60]; hard = []
    for j in nb:
        cj = [s for s in SEG[j]['own'] if s not in used]; al = [s for s in cj if float(E[s] @ wi) < thr]; st['hard_sentences_seen'] += len(cj); st['hard_sentences_excluded'] += len(cj) - len(al)
        if al: s = max(al, key=lambda s: float(E[s] @ wi)); hard.append(s); used.add(s)
        if len(hard) >= 12: break
    sv = [j for j in byv[x['video']] if abs(a_[j] - a_[i]) >= 60 and cs[j] < SAMEV]; rng.shuffle(sv); same = []
    for j in sv:
        al = [s for s in SEG[j]['own'] if s not in used and SE[s]['s'] not in x['text'] and float(E[s] @ wi) < thr]
        if al: s = rng.choice(al); same.append(s); used.add(s)
        if len(same) >= 2: break
    okj = np.where(ok)[0]; rnd = []
    while len(rnd) < 12:
        j = int(okj[rng.randrange(len(okj))]); cj = [s for s in SEG[j]['own'] if s not in used]
        if cj: s = rng.choice(cj); rnd.append(s); used.add(s)
    vm = []
    while len(vm) < 4:
        s = VMT[rng.randrange(len(VMT))]
        if s not in used and SE[s]['video'] != x['video']: vm.append(s); used.add(s)
    nh = 4 + (4 - len(own)) + (2 - len(same)); cand += [(s, 1) for s in hard[:nh]] + [(s, 2) for s in same] + [(s, 3) for s in rnd[:2]] + [(s, 4) for s in vm]; extra = [(s, 3) for s in rnd[2:]]
    while len(cand) < K: cand.append(extra.pop(0))
    assert len(cand) == K and len({s for s, _ in cand}) == K; C[i] = [s for s, _ in cand]; T[i] = [t for _, t in cand]; CS[i] = E[C[i]] @ wi; hard_cos += [float(v) for v, t in zip(CS[i], T[i]) if t == 1]
    for t in range(5): st[f'type{t}'] += int((T[i] == t).sum())
    st['segments_with_same_video_sentences'] += int(len(same) > 0)
def top1(tau, m):
    z = CS[m] / tau; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True); return p
m = RK & tr; lo, hi = 0.001, 1.0
for _ in range(60):
    mid = (lo * hi) ** 0.5
    if np.median(top1(mid, m).max(1)) > 0.5: lo = mid
    else: hi = mid
tau = float((lo * hi) ** 0.5); P = top1(tau, RK); Tm = T[RK]; ent = float(-(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean())
info = dict(tau_t=tau, margin=MARGIN, same_video_max_cos=SAMEV, k=K, segments=N, with_ranking=int(RK.sum()), train_with_ranking=int(m.sum()), held_with_ranking=int((RK & ~tr).sum()), counts=dict(st),
            teacher_top1_median_train=float(np.median(top1(tau, m).max(1))), teacher_top1_mean=float(P.max(1).mean()), teacher_entropy_mean=ent, kl_teacher_vs_uniform_mean=float(np.log(K) - ent),
            teacher_mass_by_type={t: float((P * (Tm == t)).sum(1).mean()) for t in range(5)}, teacher_top1_is_own=float((Tm[np.arange(len(Tm)), P.argmax(1)] == 0).mean()),
            cos_mean_by_type={t: float(CS[RK][Tm == t].mean()) for t in range(5)}, own_cos_mean=float(np.mean(own_cos)), hard_cos_mean=float(np.mean(hard_cos)))
np.savez(f'{OD}/cands.npz', C=C, T=T, cos=CS, rank=RK); json.dump(info, open(f'{OD}/cands.json', 'w'), indent=1); print(json.dumps(info, indent=1))
i = int(np.where(RK)[0][0]); print('example segment', SEG[i]['stream'], SEG[i]['t'])
for s, t, c_, p_ in zip(C[i], T[i], CS[i], top1(tau, np.arange(N) == i)[0]): print(int(t), round(float(c_), 3), round(float(p_), 3), SE[int(s)]['s'][:110])
