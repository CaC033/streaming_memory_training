
"""lvb_q3o_native.py: Qwen3-Omni-30B-A3B-Instruct on LVBench the way the model is used offline (qwen-omni-utils defaults): fps 2, at most
768 frames uniformly over the whole video, per-frame pixels capped so that all video tokens fit 0.9 x 128,000; frames resized to multiples
of 32; optional audio track (16 kHz mono, use_audio_in_video). The prompt without the question is prefilled once per video (all LVBench
questions are asked at the end); each question is then scored on that cache (letter log-probs, same prompt as our runs)."""
import os, sys, json, math, time, argparse, numpy as np, torch
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--audio', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--check', type=int, default=0); ap.add_argument('--maxsec', type=float, default=0)
args = ap.parse_args()
from memq3o import *
from decord import VideoReader, AudioReader, cpu as dcpu
B0 = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VR = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw'
Q = [json.loads(l) for l in open(f'{B0}/data/lvb_full_stream.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video_rel'], []).append(x)
F_ = 32; FPS = 2.0; MAXF = 768; MINP = 128 * F_ * F_; FRAME_MAXP = 768 * F_ * F_; TOTP = 128000 * F_ * F_ * 0.9
def smart_resize(h, w, factor, min_pixels, max_pixels):
    hb = max(factor, round(h / factor) * factor); wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels); hb = max(factor, math.floor(h / beta / factor) * factor); wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w)); hb = math.ceil(h * beta / factor) * factor; wb = math.ceil(w * beta / factor) * factor
    return hb, wb
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
order = sorted(byv, key=lambda v: (-max(float(x['realtime']) for x in byv[v]), v))
vids = args.videos.split(',') if args.videos else order[args.part::args.nparts]
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        r = json.loads(l)
        if r.get('kind') == 'q': done.add(r['id'])
fo = open(args.out, 'a')
for v in vids:
    qs = byv[v]
    if all(x['id'] in done for x in qs): continue
    t0 = time.time(); path = f'{VR}/{v}.mp4'
    vr = VideoReader(path, ctx=dcpu(0)); n = len(vr); fps = vr.get_avg_fps(); h0, w0 = vr[0].shape[:2]; dur = n / fps
    T_end = max(float(x['realtime']) for x in qs); T_end = min(T_end, args.maxsec) if args.maxsec > 0 else T_end; n_use = min(n, int(T_end * fps))   # frames up to the question time (= video end for LVBench)
    nf = min(min(max(n_use / fps * FPS, 4), min(MAXF, n_use)), n_use); nf = int(nf // 2 * 2)
    idx = np.linspace(0, n_use - 1, nf).round().astype(int).tolist()
    maxp = max(min(FRAME_MAXP, TOTP / nf * 2), int(MINP * 1.05)); H_, W_ = smart_resize(h0, w0, F_, MINP, maxp); del vr
    vr = VideoReader(path, ctx=dcpu(0), width=W_, height=H_); arr = np.concatenate([vr.get_batch(idx[i:i + 128]).asnumpy() for i in range(0, len(idx), 128)], 0); del vr
    sfps = nf / (n_use / fps)
    meta = VideoMetadata(total_num_frames=nf, fps=sfps, frames_indices=list(range(nf)), duration=n_use / fps, video_backend='decord')
    content = [{'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]
    aud = None
    if args.audio:
        try:
            ar = AudioReader(path, ctx=dcpu(0), sample_rate=16000, mono=True); aud = ar[:].asnumpy().reshape(-1)[:int(n_use / fps * 16000)].astype(np.float32); del ar
        except Exception as e: print('no audio', v, repr(e)[:80], flush=True); aud = None
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
    pre, post = tmpl.split('@@Q@@')
    kw = dict(videos=[np.ascontiguousarray(arr)], video_metadata=[meta], do_sample_frames=False, fps=sfps, return_tensors='pt',
              size={'shortest_edge': 4096, 'longest_edge': 400_000_000})
    if aud is not None: kw.update(audio=[aud], use_audio_in_video=True)
    inp = dict(proc(text=[pre], **kw)); del arr
    inp = {k: (t.to(DEV) if hasattr(t, 'to') else t) for k, t in inp.items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    if 'input_features' in inp: inp['input_features'] = inp['input_features'].to(torch.bfloat16)
    L = inp['input_ids'].shape[1]; nvt = int((inp['input_ids'] == VTOK).sum()); nat = int((inp['input_ids'] == model.config.audio_token_id).sum())
    with torch.no_grad():   # same as the HF thinker forward, but the vision tower runs one temporal patch at a time (768 frames at once OOM)
        ids = inp['input_ids']; e = model.get_input_embeddings()(ids); afl = None
        if aud is not None:
            afl = inp['feature_attention_mask'].sum(1)
            af = model.get_audio_features(inp['input_features'], feature_attention_mask=inp['feature_attention_mask'], return_dict=True).last_hidden_state
            am = ids[0] == model.config.audio_token_id; assert int(am.sum()) == af.shape[0], (int(am.sum()), af.shape); e[0, am] = af.to(e.dtype)
        g = inp['video_grid_thw']; t_, h_, w_ = [int(z) for z in g[0]]; rows = h_ * w_; fe = []; ds = None
        for k in range(t_):
            vo = model.get_video_features(inp['pixel_values_videos'][k * rows:(k + 1) * rows], torch.tensor([[1, h_, w_]], device=DEV))
            fe.append(vo.pooler_output.to(e.dtype)); ds = [[] for _ in vo.deepstack_features] if ds is None else ds
            for j, d_ in enumerate(vo.deepstack_features): ds[j].append(d_.to(e.dtype))
        vm = ids[0] == VTOK; e[0, vm] = torch.cat(fe, 0)
        pos, _ = model.get_rope_index(ids, None, g, inp['attention_mask'], aud is not None, afl, inp['video_second_per_grid'])
        ds = [torch.cat(x_, 0) for x_ in ds]; del fe
        from transformers import DynamicCache
        cache = DynamicCache(config=lm.config); CH = 4096; nv0 = 0
        for a in range(0, L, CH):   # chunked prefill (one 115k-token forward OOMs in the MoE experts); same causal result
            b = min(L, a + CH); m_ = vm[a:b]; nv = int(m_.sum()); kw_ = {}
            if nv: kw_ = dict(visual_pos_masks=m_[None], deepstack_visual_embeds=[d_[nv0:nv0 + nv] for d_ in ds])
            lm(inputs_embeds=e[:, a:b], position_ids=pos[:, :, a:b], past_key_values=cache, use_cache=True, **kw_); nv0 += nv
        assert nv0 == int(vm.sum())
        del e, ds
    out = None; mp = int(pos.max()); S = dict(post=post); t1 = time.time()
    for x in qs:
        if x['id'] in done: continue
        lg, _ = answer(S, cache, mp, qtext(x)); lg = lg[:len(x['options'])].float().cpu()
        for li in FULL:
            Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, :L]; Lr.values = Lr.values[:, :, :L]
        pred = int(lg.argmax()); r = dict(kind='q', script='lvb_q3o_native', audio=int(aud is not None), id=x['id'], task=x['task'], video=v, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']))
        if args.check and x is qs[0]:
            full = pre + '\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + post
            fi = dict(proc(text=[full], **kw)); fi = {k: (t.to(DEV) if hasattr(t, 'to') else t) for k, t in fi.items()}; fi['pixel_values_videos'] = fi['pixel_values_videos'].to(torch.bfloat16)
            if 'input_features' in fi: fi['input_features'] = fi['input_features'].to(torch.bfloat16)
            with torch.no_grad(): g = model(**fi, use_audio_in_video=aud is not None, logits_to_keep=1).logits[0, -1].float()
            lo = torch.stack([torch.logsumexp(g[LET[Lt]], 0) for Lt in LETTERS])[:len(x['options'])].cpu(); r['check_maxdiff'] = round(float((lo - lg).abs().max()), 3); r['check_pred'] = int(lo.argmax())
            print('CHECK', v, 'cache', [round(float(t), 2) for t in lg], 'official', [round(float(t), 2) for t in lo], flush=True)
        fo.write(json.dumps(r) + '\n'); fo.flush()
    fo.write(json.dumps(dict(kind='video', video=v, frames=nf, wh=[W_, H_], sample_fps=round(sfps, 4), dur=round(dur, 1), tokens=L, video_tokens=nvt, audio_tokens=nat, max_pos=mp,
                             prefill_s=round(t1 - t0, 1), total_s=round(time.time() - t0, 1), mem_GB=[round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())])) + '\n'); fo.flush()
    print(v, 'frames', nf, 'wh', (W_, H_), 'tokens', L, 'video', nvt, 'audio', nat, 'time %.0f s' % (time.time() - t0), 'mem', [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())], 'maxpos', mp, flush=True)
    del cache, out, inp; torch.cuda.empty_cache(); [torch.cuda.reset_peak_memory_stats(i) for i in range(torch.cuda.device_count())]
print('ALL_DONE', flush=True)

