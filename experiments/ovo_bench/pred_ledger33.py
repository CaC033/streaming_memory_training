"""pred_ledger33.py (ovo-33, ideation run 12 card 6 'prediction ledger' premise test). No stream, no store: for each ovo-18 event
(results/lvb_s18/rec/<v>.json 'events', layer-23 cosine boundaries, 8-60 s) the frame pairs are chosen and decoded exactly as ovo_stream18.py
--write 2 --moments -1 (kpps 0.5, kmax 16, at least 4 pairs, 700-768 visual tokens per pair, fresh context, same video metadata as kf_write).
One prefill of [user: video] per event; three branches from the same cache (KV and DeltaNet state restored after each, as write_gen):
  judge_own   : the prediction written at the end of the previous event of this video -> 'Did this prediction come true?' Yes/No log-probs
  judge_shuf  : the prediction of the donor video (previous video of this part, ring) written at the closest relative time
  predict     : greedy, <= 30 new tokens, one sentence about what happens right after this event (written before the next event is seen)
Outputs per video under --outdir: <v>.jsonl (one row per event: prediction + own judgment), <v>_shuf.jsonl (shuffled judgments), <v>.done.
Resumes per event."""
import os, sys, json, time, math, argparse
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument('--vidfile', default='data/lvb_stateswap_videos.txt'); ap.add_argument('--nvid', type=int, default=10)
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=2)
ap.add_argument('--videos', default='', help='comma list (smoke only; overrides --vidfile/--part)')
ap.add_argument('--nev', type=int, default=0, help='>0: only the first nev events (smoke only)')
ap.add_argument('--recdir', default='results/lvb_s18/rec'); ap.add_argument('--outdir', default='results/r33/pred')
ap.add_argument('--kpps', type=float, default=0.5); ap.add_argument('--kmax', type=int, default=16); ap.add_argument('--klo', type=int, default=700); ap.add_argument('--khi', type=int, default=768)
ap.add_argument('--pmax', type=int, default=30)
ap.add_argument('--check', type=int, default=0, help='1: on the first 2 events also run model.generate on the full template (equivalence check; smoke only)')
args = ap.parse_args()
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OD = os.path.join(B, args.outdir); os.makedirs(OD, exist_ok=True)
if args.videos or args.nev: assert 'smoke' in args.outdir, 'smoke runs must write under a smoke path'
if args.videos: vids = args.videos.split(',')
else:
    allv = [l.strip() for l in open(os.path.join(B, args.vidfile)) if l.strip()][:args.nvid]
    per = math.ceil(len(allv) / args.nparts); vids = allv[args.part * per:(args.part + 1) * per]
assert len(vids) >= 2, 'ring needs at least 2 videos per part'
print('videos', vids, flush=True)
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc3 import *          # model, proc, lm, LT, FULL, VTOK, DEV ...
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
TOK = proc.tokenizer; EMB = model.get_input_embeddings()
EOSW = sorted({TOK.convert_tokens_to_ids('<|im_end|>'), 248044} - {None})
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def kdims(w, h, lo, hi):   # same as ovo_stream18.py / lvb_kfrec.py
    best = None
    for hh in range(1, 80):
        for ww in range(1, 80):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
def first_ids(words): return sorted({TOK.encode(w_, add_special_tokens=False)[0] for w_ in words})
YES = first_ids(['Yes', ' Yes', 'yes', ' yes', 'YES']); NO = first_ids(['No', ' No', 'no', ' no', 'NO'])
assert not set(YES) & set(NO), (YES, NO)
PRED_P = ('The frames above are from {a} to {b} of the video (the part just watched). Predict what will happen in the video right after {b}. '
          'Write ONE short sentence (at most 20 words) with a concrete prediction that could be checked by watching the next part. Write only the prediction.')
JUDGE_P = ('The frames above are from {a} to {b} of the video. Before this part was shown, a viewer predicted what would happen next:\n"{p}"\n'
           'Did this prediction come true in the part shown above? Answer with Yes or No only.')
_t = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
PRE, POST = _t.split('@@Q@@'); print('PRE', repr(PRE), 'POST', repr(POST), 'YES', YES, 'NO', NO, flush=True)

def event_times(a_, b_):   # ovo_stream18.py --moments -1 rule
    nm_ = min(args.kmax, max(4, math.ceil((b_ - a_) * args.kpps - 1e-9))); nm_ = min(nm_, max(1, int(b_ - a_)))
    ts_ = []
    for i_ in range(nm_):
        t1_ = a_ + (i_ + 0.5) * (b_ - a_) / nm_; t1_ = max(a_, min(t1_, b_ - 1.0)); ts_ += [t1_, t1_ + 0.5]
    assert min(ts_) >= a_ - 1e-6 and max(ts_) <= b_ - 0.5 + 1e-6, (a_, b_, ts_)
    return nm_, ts_

@torch.no_grad()
def prefill(VR, a_, b_):
    nm_, ts_ = event_times(a_, b_)
    fr = VR['vr'].get_batch([min(VR['n'] - 1, int(round(t_ * VR['fps']))) for t_ in ts_]).asnumpy()
    K_ = len(fr); meta = VideoMetadata(total_num_frames=K_, fps=K_ / max(1e-6, b_ - a_), frames_indices=list(range(K_)), duration=float(b_ - a_), video_backend='decord')
    inp = proc(text=[PRE], videos=[np.ascontiguousarray(fr)], video_metadata=[meta], do_sample_frames=False,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    assert bool(inp['attention_mask'].all()), 'padding in a single-sample prefill'
    ids = inp['input_ids'].to(DEV)
    pos, _ = model.model.get_rope_index(ids, inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vo = model.model.get_video_features(inp['pixel_values_videos'].to(DEV, torch.bfloat16), inp['video_grid_thw'].to(DEV), return_dict=True)
    vf = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    e = EMB(ids); m = ids[0] == VTOK; assert int(m.sum()) == vf.shape[0], (int(m.sum()), vf.shape)
    e[0, m] = vf
    cache = lm(inputs_embeds=e, position_ids=pos, past_key_values=None, use_cache=True).past_key_values
    return cache, int(pos.max()), nm_, int(m.sum()), ids.shape[1], (fr, meta)

@torch.no_grad()
def branch_judge(c, mp, text):
    st = lin_states(c); orig = kv_of(c)
    try:
        sid = TOK.encode(text + POST, add_special_tokens=False)
        e = EMB(torch.tensor([sid], device=DEV)); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        lp = torch.log_softmax(model.lm_head(h)[0].float(), -1)
        ly = float(torch.logsumexp(lp[YES], 0)); ln = float(torch.logsumexp(lp[NO], 0))
        top = TOK.decode([int(lp.argmax())])
    finally:
        set_kv(c, orig); set_lin(c, st)
    return dict(p_yes=round(1.0 / (1.0 + math.exp(ln - ly)), 5), lp_yes=round(ly, 4), lp_no=round(ln, 4), mass=round(math.exp(ly) + math.exp(ln), 4), top=top)

@torch.no_grad()
def branch_predict(c, mp, text, nmax):
    st = lin_states(c); orig = kv_of(c); gen = []
    try:
        sid = TOK.encode(text + POST, add_special_tokens=False)
        e = EMB(torch.tensor([sid], device=DEV)); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
        nxt = int(model.lm_head(h)[0].argmax()); pos_ = mp + 1 + len(sid)
        for _ in range(nmax):
            if nxt in EOSW: break
            gen.append(nxt)
            e = EMB(torch.tensor([[nxt]], device=DEV)); p = torch.full((3, 1, 1), pos_, device=DEV, dtype=torch.long); pos_ += 1
            h = lm(inputs_embeds=e, position_ids=p, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
            nxt = int(model.lm_head(h)[0].argmax())
        hit = len(gen) == nmax
    finally:
        set_kv(c, orig); set_lin(c, st)
    return TOK.decode(gen, skip_special_tokens=True).strip().replace('\n', ' '), len(gen), hit

def load_events(v):
    R_ = json.load(open(os.path.join(B, args.recdir, f'{v}.json'))); assert R_['video'] == v and R_['mode'] == 2 and R_['kpps'] == args.kpps and R_['kmax'] == args.kmax
    ev = [(int(a_), int(b_)) for a_, b_, _ in R_['events']]
    assert sum(event_times(a_, b_)[0] for a_, b_ in ev) == R_['n_pairs'], (v, 'pair count differs from the ovo-18 record')
    for (a1, b1), (a2, b2) in zip(ev, ev[1:]): assert b1 == a2 and b1 > a1, (v, a1, b1, a2)
    if args.nev: ev = ev[:args.nev]
    return ev, float(ev[-1][1])
def rows(path):
    if not os.path.exists(path): return []
    out, bad = [], False
    for l in open(path):
        try: out.append(json.loads(l))
        except Exception: bad = True
    if bad:   # partial last line after a preemption kill: rewrite with the complete rows only
        with open(path + '.tmp', 'w') as f_: f_.write(''.join(json.dumps(r) + '\n' for r in out))
        os.replace(path + '.tmp', path)
    return out
def own_path(v): return os.path.join(OD, f'{v}.jsonl')
def shuf_path(v): return os.path.join(OD, f'{v}_shuf.jsonl')
def is_done(v): return os.path.exists(os.path.join(OD, f'{v}.done'))
def donor_preds(d):   # [(rel_time_written, k, text)] from a finished donor video
    ev_d, dur_d = load_events(d); out = []
    for r in rows(own_path(d)):
        if r.get('pred') is not None: out.append((ev_d[r['k']][1] / dur_d, r['k'], r['pred']))
    assert out, d
    return out
def open_video(v):
    p_ = f'/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw/{v}.mp4'
    vr0 = VideoReader(p_, ctx=dcpu(0)); h0, w0 = vr0[0].shape[:2]; del vr0
    W_, H_ = kdims(w0, h0, args.klo, args.khi); vr = VideoReader(p_, ctx=dcpu(0), width=W_, height=H_)
    return dict(vr=vr, fps=vr.get_avg_fps(), n=len(vr), wh=(W_, H_))

def run(v, donor, own=True):
    ev, dur = load_events(v); VR = open_video(v)
    have = {r['k']: r for r in rows(own_path(v))}; haves = {r['k'] for r in rows(shuf_path(v))}
    assert sorted(have) == list(range(len(have))), (v, sorted(have))
    if own and donor is None: print(f'{v}: no finished donor yet, shuffled judgments deferred', flush=True)
    DP = donor_preds(donor) if donor is not None else None
    fo = open(own_path(v), 'a'); fs = open(shuf_path(v), 'a'); t0 = time.time(); nn_ = 0
    for k, (a_, b_) in enumerate(ev):
        need_own = own and k not in have; need_shuf = DP is not None and k > 0 and k not in haves
        if not need_own and not need_shuf: continue
        if need_own and k > 0: assert k - 1 in have, (v, k)
        cache, mp, npairs, nvt, L_, fm = prefill(VR, a_, b_)
        if args.check and own and k < 2:
            assert 'smoke' in args.outdir
            txt_ = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PRED_P.format(a=mmss(a_), b=mmss(b_))}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp_ = proc(text=[txt_], videos=[np.ascontiguousarray(fm[0])], video_metadata=[fm[1]], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
            inp_ = {k_: (v_.to(DEV) if hasattr(v_, 'to') else v_) for k_, v_ in dict(inp_).items()}; inp_['pixel_values_videos'] = inp_['pixel_values_videos'].to(torch.bfloat16)
            g_ = model.generate(**inp_, max_new_tokens=args.pmax, do_sample=False, eos_token_id=EOSW, pad_token_id=TOK.pad_token_id)[0, inp_['input_ids'].shape[1]:]
            mine_ = branch_predict(cache, mp, PRED_P.format(a=mmss(a_), b=mmss(b_)), args.pmax)[0]
            print('CHECK generate:', repr(TOK.decode(g_, skip_special_tokens=True).strip()), '| shared prefill:', repr(mine_), flush=True)
        if need_own:
            r = dict(video=v, k=k, a=a_, b=b_, npairs=npairs, nvt=nvt, prefix_tok=L_, dur=dur)
            if k > 0:
                pp = have[k - 1]['pred']; r['judge_own'] = branch_judge(cache, mp, JUDGE_P.format(a=mmss(a_), b=mmss(b_), p=pp)); r['pred_from_k'] = k - 1
            if k < len(ev) - 1:
                r['pred'], r['pred_ntok'], r['pred_hit'] = branch_predict(cache, mp, PRED_P.format(a=mmss(a_), b=mmss(b_)), args.pmax)
            else: r['pred'] = None
            fo.write(json.dumps(r) + '\n'); fo.flush(); have[k] = r
        if need_shuf:
            rel = a_ / dur; j = int(np.argmin([abs(x[0] - rel) for x in DP])); rd, kd, pd = DP[j]
            s = dict(video=v, k=k, a=a_, b=b_, donor=donor, donor_k=kd, donor_rel=round(rd, 4), rel=round(rel, 4), donor_pred=pd)
            s['judge_shuf'] = branch_judge(cache, mp, JUDGE_P.format(a=mmss(a_), b=mmss(b_), p=pd))
            fs.write(json.dumps(s) + '\n'); fs.flush(); haves.add(k)
        del cache; nn_ += 1
        if nn_ % 25 == 0: print(f'{v} k={k}/{len(ev)} {time.time() - t0:.0f}s', flush=True)
    fo.close(); fs.close()
    if own and len(have) == len(ev): open(os.path.join(OD, f'{v}.done'), 'w').write(json.dumps(dict(n_events=len(ev), s=round(time.time() - t0, 1))))
    print(f'{v} done own={len(have)}/{len(ev)} shuf={len(haves)}/{len(ev) - 1} donor={donor} {time.time() - t0:.0f}s', flush=True)

# ring inside the part: donor of vids[i] = vids[i-1]; vids[0] gets its shuffled judgments after vids[-1] is finished (second prefill)
for i, v in enumerate(vids):
    d = vids[i - 1] if i > 0 else None
    run(v, d if (d is not None and is_done(d)) else None)
for i, v in enumerate(vids):
    d = vids[i - 1]
    ev, _ = load_events(v)
    if len(rows(shuf_path(v))) < len(ev) - 1 and is_done(d): run(v, d, own=False)
print('ALL DONE', flush=True)

