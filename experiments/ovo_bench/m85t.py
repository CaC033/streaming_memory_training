"""ovo-85 teacher pass (frozen Qwen3.5-9B, design-independent part). Per NExT-QA video (test 1,000 + val 570):
(1) whole video, 2 fps, 1-s chunks, 98-112 vis tokens (ovo-80 decode/mk_S/visb/encode, original flash path = ovo-80 'flash'):
    for each question: 5 letter scores; outputs of the 8 full-attention layers (hidden_states[li+1], li in 3,7,...,31; the last one is
    after the final norm) at the last suffix token and averaged over the question+options tokens -> (2, 8, 4096) fp16.
    Also question-only scores (no video).
(2) each window (nW = ceil(nC/30) near-equal windows, same as m85w.py; local timestamps from 0): greedy description with a fixed
    question-agnostic prompt, max 200 new tokens, batched (left padding); per generated token the top-64 log-probs (full-vocab
    log_softmax) and ids.
Output (append-only, resumable): results/r85/teacher/{qa,desc}_partNN.{jsonl,bin}."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--outdir', required=True); ap.add_argument('--tag', default='')
ap.add_argument('--gbatch', type=int, default=8); ap.add_argument('--maxnew', type=int, default=200); ap.add_argument('--smoke', type=int, default=0)
a = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m80 import *
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
SP = json.load(open(f'{B}/results/r85/split.json'))
VV = {x['video']: x for x in json.load(open(f'{B}/results/r80/videos.json')) + json.load(open(f'{B}/results/r85/videos_val.json'))}
ALLV = sorted(SP['test_videos'] + SP['val_videos'])
vids = a.videos.replace(':', ',').split(',') if a.videos else ALLV[a.part::a.nparts]
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
TOPK = 64; EOS = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
os.makedirs(a.outdir, exist_ok=True); tag = a.tag or 'part%02d' % a.part
FQ, FD = f'{a.outdir}/qa_{tag}', f'{a.outdir}/desc_{tag}'
done_q, done_w = set(), set()
for fn, st, key in ((FQ, done_q, lambda r: r['video']), (FD, done_w, lambda r: (r['video'], tuple(r['win'])))):
    if os.path.exists(fn + '.jsonl'):
        for l in open(fn + '.jsonl'):
            try: st.add(key(json.loads(l)))
            except Exception: pass
def windows(nC):
    nW = max(1, math.ceil(nC / 30)); b = [int(round(i * nC / nW)) for i in range(nW + 1)]; return [(b[i], b[i + 1]) for i in range(nW)]
content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
qpre, qpost = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False).split('@@Q@@')
with torch.no_grad():
    ids0 = torch.tensor(proc.tokenizer.encode(qpre, add_special_tokens=False), device=DEV)
    qcache = lm(input_ids=ids0[None], position_ids=torch.arange(len(ids0), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values; qmp = len(ids0) - 1
print('videos', len(vids), 'done qa', len(done_q), 'done windows', len(done_w), 'gpu', torch.cuda.get_device_name(0), 'FULL', FULL, flush=True)
def qspan(q, post):
    """suffix ids and number of leading tokens that cover '\\n' + question + options (character-offset rule)."""
    head = '\n' + qtext(q); txt = head + INSTR + post
    enc = proc.tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True)
    nq = sum(1 for s, e in enc['offset_mapping'] if s < len(head)); return torch.tensor(enc['input_ids'], device=DEV), nq
@torch.no_grad()
def read_h(cache, mp, sid, nq):
    st = lin_states(cache); orig = kv_of(cache)
    try:
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        o = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
        g = model.lm_head(o.last_hidden_state[0, -1]).float(); sc = [float(torch.logsumexp(g[LET[L]], 0)) for L in L5]
        hs = [o.hidden_states[li + 1][0] for li in FULL]
        assert torch.equal(hs[-1], o.last_hidden_state[0])
        H = torch.stack([torch.stack([h[-1] for h in hs]), torch.stack([h[:nq].float().mean(0).to(h.dtype) for h in hs])]).half().cpu().numpy()
        return sc, H
    finally: set_kv(cache, orig); set_lin(cache, st)
def win_inputs(items):
    """items: list of (frames (2nk,H,W,3), nk). Left-padded batch, same per-chunk input building as ovo-80 mk_S (local timestamps)."""
    texts, fr, metas = [], [], []
    for F, nk in items:
        c = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nk + [{'type': 'text', 'text': '@@Q@@'}]
        t = proc.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = t.split('@@Q@@'); texts.append(pre + '\n' + DESC + post)
        fr += [np.ascontiguousarray(F[2 * k:2 * k + 2]) for k in range(nk)]
        metas += [VideoMetadata(total_num_frames=2 * nk + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nk + 1) / 2.0, video_backend='decord') for k in range(nk)]
    proc.tokenizer.padding_side = 'left'
    try: inp = dict(proc(text=texts, videos=fr, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, padding=True, return_tensors='pt'))
    finally: proc.tokenizer.padding_side = 'right'
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in inp.items()}
@torch.no_grad()
def describe(items):
    inp = win_inputs(items); L0 = inp['input_ids'].shape[1]
    out = model.generate(**inp, max_new_tokens=a.maxnew, do_sample=False, temperature=None, top_p=None, top_k=None, output_logits=True, return_dict_in_generate=True)
    seq = out.sequences[:, L0:]; lg = torch.stack(out.logits, 1)   # (B, T, V)
    res = []
    for i in range(len(items)):
        s = seq[i].tolist(); n = (s.index(EOS) + 1) if EOS in s else len(s)
        lp = torch.log_softmax(lg[i, :n].float(), -1); v, ix = lp.topk(TOPK, -1)
        assert bool((ix[:, 0] == seq[i, :n]).all()), 'greedy token is not top-1'
        res.append(dict(gen=s[:n], ids=ix.int().cpu().numpy(), lp=v.half().cpu().numpy(), cover=float(v.exp().sum(-1).mean())))
    return res, inp
@torch.no_grad()
def single_tf(item, gen):
    """B=1 teacher-forced check: log-probs of the generated tokens given clip + prompt + previous generated tokens."""
    inp = win_inputs([item]); ids = torch.cat([inp['input_ids'], torch.tensor([gen], device=DEV)], 1)
    am = torch.ones_like(ids); mt = torch.cat([inp['mm_token_type_ids'], torch.zeros(1, len(gen), dtype=inp['mm_token_type_ids'].dtype, device=DEV)], 1)
    o = model(input_ids=ids, attention_mask=am, mm_token_type_ids=mt, pixel_values_videos=inp['pixel_values_videos'], video_grid_thw=inp['video_grid_thw'])
    L0 = inp['input_ids'].shape[1]; return torch.log_softmax(o.logits[0, L0 - 1:L0 - 1 + len(gen)].float(), -1)
pend = []; T0 = time.time(); SM = {}
def flush_desc(final=False):
    global pend
    while len(pend) >= a.gbatch or (final and pend):
        batch, pend = pend[:a.gbatch], pend[a.gbatch:]; t1 = time.time()
        res, _ = describe([(F, nk) for (_, _, F, nk) in batch])
        with open(FD + '.bin', 'ab') as fb, open(FD + '.jsonl', 'a') as fj:
            for (v, w, F, nk), r in zip(batch, res):
                off = fb.tell(); fb.write(r['ids'].tobytes()); fb.write(r['lp'].tobytes())
                fj.write(json.dumps(dict(video=v, win=list(w), n=len(r['gen']), gen=r['gen'], off=off, cover=round(r['cover'], 4), eos=r['gen'][-1] == EOS)) + '\n')
        print('desc batch', len(batch), 'lens', [len(r['gen']) for r in res], 't', round(time.time() - t1, 1), flush=True)
        if a.smoke and 'tf' not in SM:
            for j in (0, len(batch) - 1):
                tf = single_tf((batch[j][2], batch[j][3]), res[j]['gen']); g = torch.tensor(res[j]['gen'], device=DEV)
                lp1 = tf.gather(1, g[:, None]).squeeze(1); lpb = torch.tensor(res[j]['lp'][:, 0], device=DEV).float()
                SM.setdefault('tf', []).append(dict(j=j, n=len(g), argmax_agree=float((tf.argmax(-1) == g).float().mean()), max_abs_lp_diff=float((lp1 - lpb).abs().max()), mean_abs=float((lp1 - lpb).abs().mean())))
            print('CHECK batched-generate vs single teacher-forced', SM['tf'], flush=True)
            for j in range(min(3, len(batch))): print('DESC', batch[j][0], batch[j][1], repr(proc.tokenizer.decode(res[j]['gen'])), flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {}
def get(v): x = VV[v]; F, nC = decode(x); return F, nC
if vids: fut[vids[0]] = EX.submit(get, vids[0])
for j, v in enumerate(vids):
    F, nC = fut.pop(v).result()
    if j + 1 < len(vids): fut[vids[j + 1]] = EX.submit(get, vids[j + 1])
    W = windows(nC); need_w = [w for w in W if (v, tuple(w)) not in done_w]
    if v not in done_q:
        t1 = time.time(); x = VV[v]; S = mk_S(F, nC)
        for i in range(0, nC, BLOCK): visb(S, list(range(i, min(i + BLOCK, nC))))
        vrms = float(torch.cat([S['VC'][k].float() for k in range(nC)]).pow(2).mean(-1).sqrt().mean())
        cache, mp = encode(S, None, False); sc, Hs, nqs = [], [], []
        for q in x['qs']:
            sid, nq = qspan(q, S['post']); s_, H = read_h(cache, mp, sid, nq); sc.append(s_); Hs.append(H); nqs.append(nq)
            if a.smoke and 'span' not in SM: SM['span'] = 1; print('CHECK question span', repr(proc.tokenizer.decode(sid[:nq].tolist())), '| rest', repr(proc.tokenizer.decode(sid[nq:].tolist())), flush=True)
        qo = [read(qcache, qmp, torch.tensor(proc.tokenizer.encode('\n' + qtext(q) + INSTR + qpost, add_special_tokens=False), device=DEV)) for q in x['qs']]
        del cache, S; torch.cuda.empty_cache()
        with open(FQ + '.bin', 'ab') as fb, open(FQ + '.jsonl', 'a') as fj:
            off = fb.tell(); fb.write(np.stack(Hs).astype(np.float16).tobytes())
            fj.write(json.dumps(dict(video=v, nC=nC, keys=[q['key'] for q in x['qs']], gt=[q['answer'] for q in x['qs']], type=[q['type'] for q in x['qs']],
                                     teacher=sc, qonly=qo, nq=nqs, off=off, vis_rms=vrms, t=round(time.time() - t1, 2))) + '\n')
    for w in need_w: pend.append((v, w, F[2 * w[0]:2 * w[1]].copy(), w[1] - w[0]))
    del F; flush_desc()
    print(v, 'nC', nC, 'windows', len(W), 'elapsed', round(time.time() - T0), flush=True)
flush_desc(final=True)
print('ALL_DONE', round(time.time() - T0), 'smoke', json.dumps(SM), flush=True)
