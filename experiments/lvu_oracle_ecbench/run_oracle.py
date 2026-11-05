import os, sys, json, re, time, math, hashlib, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.video_utils import VideoMetadata
from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half
from torchcodec.decoders import VideoDecoder

SEG = 30; FPS = 1.0; W = 448
LAYERS = [4, 8, 12, 16, 20, 24, 28]
BUDGETS = [0.10, 0.25]
ap = argparse.ArgumentParser()
ap.add_argument('--qfile'); ap.add_argument('--qids', default=None)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--out'); ap.add_argument('--model'); ap.add_argument('--videos')
args = ap.parse_args()
os.makedirs(os.path.join(args.out, 'raw'), exist_ok=True); os.makedirs(os.path.join(args.out, 'scores'), exist_ok=True)
Q = [json.loads(l) for l in open(args.qfile)]
if args.qids: keep = set(json.load(open(args.qids))); Q = [q for q in Q if q['qid'] in keep]
Q = Q[args.shard::args.nshards]
print('GPU', torch.cuda.get_device_name(0), 'n_questions', len(Q), flush=True)

proc = AutoProcessor.from_pretrained(args.model)
model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model
VTOK = model.config.video_token_id
VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>')
EOS = {proc.tokenizer.eos_token_id, proc.tokenizer.convert_tokens_to_ids('<|im_end|>'), proc.tokenizer.convert_tokens_to_ids('<|endoftext|>')}
DEV = 'cuda'

def mmss(s): s = int(s); return f"{s//60:02d}:{s%60:02d}"
_dec = {}
def decoder(video):
    if video not in _dec: _dec.clear(); _dec[video] = VideoDecoder(os.path.join(args.videos, video + '.mp4'))
    return _dec[video]
def duration(video):
    m = decoder(video).metadata
    d = m.duration_seconds if m.duration_seconds else m.end_stream_seconds
    return float(d)
def frames_at(video, secs):
    d = decoder(video); dur = duration(video)
    fr = d.get_frames_played_at(seconds=[min(s, dur - 0.05) for s in secs]).data
    H, Wd = fr.shape[-2:]; h = int(round(H * W / Wd / 2) * 2)
    fr = F.interpolate(fr.float(), size=(h, W), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
    return fr.permute(0, 2, 3, 1).contiguous().numpy()
def meta(secs, dur):
    return VideoMetadata(total_num_frames=int(dur), fps=FPS, frames_indices=[int(s) for s in secs], duration=dur, video_backend='torchcodec')

def build_segments(q, dur):
    nseg = int(math.ceil(dur / SEG)); E = set()
    for a, b in q['intervals']:
        for k in range(int(a) // SEG, int(max(b - 1, a)) // SEG + 1):
            if k < nseg: E.add(k)
    E = sorted(E)
    cand = [k for k in range(nseg) if all(abs(k - e) >= 2 for e in E)]
    rng = np.random.default_rng(int(hashlib.md5(q['qid'].encode()).hexdigest()[:8], 16))
    D = sorted(rng.choice(cand, size=min(len(E), len(cand)), replace=False).tolist()) if cand else []
    return E, D, sorted(E + D)
def seg_secs(k, dur): return [t + 0.5 for t in range(k * SEG, min((k + 1) * SEG, int(dur)))]

def chat(content):
    return proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
def prep(content, vids=None, metas=None):
    kw = dict(text=[chat(content)], return_tensors='pt')
    if vids: kw.update(videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000})
    return proc(**kw).to(DEV)
@torch.no_grad()
def gen(inputs, max_new):
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    return proc.tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
@torch.no_grad()
def encode_layout(inputs):
    ids = inputs['input_ids']
    emb = model.model.get_input_embeddings()(ids)
    ve, ds = model.model.get_video_features(inputs['pixel_values_videos'], inputs['video_grid_thw'])
    ve = torch.cat(ve, 0).to(emb.dtype); vmask = ids == VTOK
    assert int(vmask.sum()) == ve.shape[0]
    emb[vmask] = ve
    pos, _ = model.model.get_rope_index(ids, None, inputs['video_grid_thw'], attention_mask=inputs['attention_mask'])
    return emb, pos, vmask, ds
@torch.no_grad()
def decode_subset(emb, pos, vmask, ds, keep_vis, max_new=16):
    vidx = vmask[0].nonzero().squeeze(1)
    keep = (~vmask[0]).clone(); keep[vidx[keep_vis]] = True
    e = emb[:, keep]; p = pos[:, :, keep]; vm = vmask[:, keep]; dsk = [d[keep_vis] for d in ds]
    out = lm(inputs_embeds=e, position_ids=p, visual_pos_masks=vm, deepstack_visual_embeds=dsk, use_cache=True)
    pkv = out.past_key_values; h = out.last_hidden_state[:, -1]
    cur = int(p.max().item()); L = e.shape[1]; toks = []
    for step in range(max_new):
        nt = int(model.lm_head(h).argmax(-1).item())
        if nt in EOS: break
        toks.append(nt); cur += 1
        te = model.model.get_input_embeddings()(torch.tensor([[nt]], device=DEV))
        pp = torch.full((3, 1, 1), cur, device=DEV, dtype=p.dtype)
        out = lm(inputs_embeds=te, position_ids=pp, past_key_values=pkv, use_cache=True, cache_position=torch.tensor([L + step], device=DEV))
        pkv = out.past_key_values; h = out.last_hidden_state[:, -1]
    return proc.tokenizer.decode(toks, skip_special_tokens=True).strip(), int(keep.sum())

class Prober:
    def __init__(s):
        s.active = False; s.res = {}
        for l in LAYERS: lm.layers[l].self_attn.register_forward_pre_hook(s.mk(l), with_kwargs=True)
    def mk(s, l):
        attn = lm.layers[l].self_attn
        def fn(mod, a, kw):
            if not s.active: return
            hs = kw['hidden_states']; cos, sin = kw['position_embeddings']
            B, N, _ = hs.shape; hd = attn.head_dim; P = s.pidx; V = s.vidx
            q = attn.q_norm(attn.q_proj(hs[:, P]).view(B, len(P), -1, hd)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hs).view(B, N, -1, hd)).transpose(1, 2)
            cq, sq = cos[:, P].unsqueeze(1), sin[:, P].unsqueeze(1); ck, sk = cos.unsqueeze(1), sin.unsqueeze(1)
            q = q * cq + rotate_half(q) * sq; k = k * ck + rotate_half(k) * sk
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            lg = (q.float() @ k.float().transpose(-1, -2)) * attn.scaling
            mask = torch.arange(N, device=hs.device)[None, :] > P[:, None]
            w = lg.masked_fill(mask[None, None], float('-inf')).softmax(-1)[0]
            s.res[l] = w[:, :, V].mean((0, 1)).float().cpu()
        return fn
    @torch.no_grad()
    def score(s, inputs):
        ids = inputs['input_ids'][0]
        s.vidx = (ids == VTOK).nonzero().squeeze(1)
        last = int((ids == VEND).nonzero().max()); s.pidx = torch.arange(last + 1, len(ids), device=ids.device)
        s.res = {}; s.active = True
        model.model(**inputs); s.active = False
        return torch.stack([s.res[l] for l in LAYERS]).numpy()
prober = Prober()

def first_int(s):
    m = re.search(r'-?\d+', s or ''); return m.group(0) if m else ''
def agg_ans(s):
    m = re.findall(r'Answer:\s*\**\s*(-?\d+)', s or '')
    if m: return m[-1]
    lines = [x for x in (s or '').splitlines() if x.strip()]
    return first_int(lines[-1]) if lines else ''
def parse_list(s):
    m = re.search(r'\[.*\]', s or '', re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None

for q in Q:
    outp = os.path.join(args.out, 'raw', q['qid'] + '.json')
    if os.path.exists(outp): print('skip', q['qid'], flush=True); continue
    t0 = time.time(); rec = dict(qid=q['qid'], qtype=q['qtype'], gt=q['answer'], question=q['question'], video=q['video'], gpu=torch.cuda.get_device_name(0))
    dur = duration(q['video']); E, D, S = build_segments(q, dur)
    rec.update(duration=dur, E=E, D=D, S=S); qq = q['question']
    segf = {k: frames_at(q['video'], seg_secs(k, dur)) for k in S}
    segm = {k: meta(seg_secs(k, dur), dur) for k in S}
    def rng_lab(k): return f"{mmss(k*SEG)}-{mmss(min((k+1)*SEG, dur))}"
    # ---- per-segment passes
    qscore, gscore, c2, c3 = {}, {}, {}, {}
    for k in S:
        intro = f"Question: {qq}\nThe video below is one 30-second clip ({rng_lab(k)}) taken from a much longer video."
        inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}"}], [segf[k]], [segm[k]])
        qscore[k] = prober.score(inp)
        inp = prep([{'type': 'text', 'text': "The video below is one 30-second clip taken from a much longer video."}, {'type': 'video'}, {'type': 'text', 'text': "Describe this clip."}], [segf[k]], [segm[k]])
        gscore[k] = prober.score(inp)
        inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nConsidering only this clip, how many instances relevant to the question are visible in it? Answer with a single integer only (0 if none)."}], [segf[k]], [segm[k]])
        c2[k] = gen(inp, 16)
        inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nConsidering only this clip ({rng_lab(k)}), list each distinct occurrence in it that is relevant to the question. An occurrence is one continuous event or one distinct entity, not a single frame. Output a JSON list of at most 8 items, each {{\"start\": \"mm:ss\", \"end\": \"mm:ss\", \"description\": \"<short description>\"}}, using times of the full video. If an occurrence is already in progress at the clip start or still ongoing at the clip end, use the clip start or end time. Output [] if there is none. Output only the JSON."}], [segf[k]], [segm[k]])
        c3[k] = gen(inp, 400)
    rec['t_perseg'] = time.time() - t0
    rec['C2_seg'] = {str(k): c2[k] for k in S}
    rec['C2'] = str(sum(int(first_int(c2[k]) or 0) for k in S))
    rec['C3_seg'] = {str(k): c3[k] for k in S}
    rec['C3_nitems'] = {str(k): (len(parse_list(c3[k])) if isinstance(parse_list(c3[k]), list) else None) for k in S}
    notes = "\n".join(f"Clip {rng_lab(k)}: {c3[k]}" for k in S)
    agg_prompt = (f"Question: {qq}\nA long video was split into 30-second clips. For each clip below, the notes list the instances relevant to the question that were found in that clip (times in mm:ss). "
                  "Each note gives the start and end time of one occurrence. An occurrence that is still ongoing at the end of a clip and continues at the start of the next clip with a similar description is the same occurrence and must be counted once. The same entity may also reappear in several clips. Merge duplicates according to what the question counts, then answer it.\n\n"
                  f"{notes}\n\nReason in at most 5 sentences, then give the final answer on the last line in the form 'Answer: <integer>'.")
    rec['C3_agg_out'] = gen(prep([{'type': 'text', 'text': agg_prompt}]), 768)
    m = re.findall(r'Answer:\s*\**\s*(-?\d+)', rec['C3_agg_out'])
    if m: rec['C3'] = m[-1]; rec['C3_fallback'] = False
    else:
        msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': agg_prompt}]}, {'role': 'assistant', 'content': [{'type': 'text', 'text': rec['C3_agg_out']}]},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'Output only the final integer answer.'}]}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rec['C3_fb_out'] = gen(proc(text=[txt], return_tensors='pt').to(DEV), 16)
        rec['C3'] = first_int(rec['C3_fb_out']); rec['C3_fallback'] = True
    np.savez_compressed(os.path.join(args.out, 'scores', q['qid'] + '.npz'), **{f"q_{k}": qscore[k] for k in S}, **{f"g_{k}": gscore[k] for k in S})
    # ---- C1 layout (question-first) + manual path + C4-in
    t1 = time.time()
    head = f"Question: {qq}\nBelow are {len(S)} short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."
    tail = f"Question: {qq}\nAnswer with a single integer only."
    content = [{'type': 'text', 'text': head}]
    for i, k in enumerate(S): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
    content += [{'type': 'text', 'text': tail}]
    inp = prep(content, [segf[k] for k in S], [segm[k] for k in S])
    rec['C1_len'] = int(inp['input_ids'].shape[1])
    rec['C1_out'] = gen(inp, 16); rec['C1'] = first_int(rec['C1_out'])
    emb, pos, vmask, ds = encode_layout(inp)
    counts = (inp['video_grid_thw'].prod(-1) // 4).tolist()
    for k, n in zip(S, counts): assert n == qscore[k].shape[1], (k, n, qscore[k].shape)
    nvis = int(sum(counts)); rec['n_vis'] = nvis
    allk = torch.ones(nvis, dtype=torch.bool, device=DEV)
    rec['C1m_out'], _ = decode_subset(emb, pos, vmask, ds, allk); rec['C1m'] = first_int(rec['C1m_out'])
    offs = np.cumsum([0] + counts)
    sc = {'qmid': {k: qscore[k][[2, 3, 4]].mean(0) for k in S}, 'qearly': {k: qscore[k][[0, 1]].mean(0) for k in S}, 'gen': {k: gscore[k][[2, 3, 4]].mean(0) for k in S}}
    rng = np.random.default_rng(int(hashlib.md5((q['qid'] + 'rand').encode()).hexdigest()[:8], 16))
    for r in BUDGETS:
        rr = int(r * 100)
        for name in ['qmid', 'qearly', 'gen', 'rand']:
            kv = np.zeros(nvis, dtype=bool)
            for i, k in enumerate(S):
                n = counts[i]; kk = max(1, math.ceil(r * n))
                idx = rng.choice(n, kk, replace=False) if name == 'rand' else np.argsort(-sc[name][k])[:kk]
                kv[offs[i] + idx] = True
            o, ln = decode_subset(emb, pos, vmask, ds, torch.from_numpy(kv).to(DEV))
            rec[f'C4in_{name}_{rr}_out'] = o; rec[f'C4in_{name}_{rr}'] = first_int(o); rec[f'C4in_{name}_{rr}_len'] = ln
        g = np.concatenate([sc['qmid'][k] for k in S]); K = max(1, math.ceil(r * nvis))
        kv = np.zeros(nvis, dtype=bool); kv[np.argsort(-g)[:K]] = True
        o, ln = decode_subset(emb, pos, vmask, ds, torch.from_numpy(kv).to(DEV))
        rec[f'C4in_qmidG_{rr}_out'] = o; rec[f'C4in_qmidG_{rr}'] = first_int(o); rec[f'C4in_qmidG_{rr}_len'] = ln
        rec[f'C4in_qmidG_{rr}_segshare'] = {str(k): int(kv[offs[i]:offs[i+1]].sum()) for i, k in enumerate(S)}
    del emb, pos, vmask, ds, inp; torch.cuda.empty_cache()
    rec['t_c1c4'] = time.time() - t1
    # ---- C1-std (video first)
    content = [{'type': 'text', 'text': f"Below are {len(S)} short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."}]
    for i, k in enumerate(S): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
    content += [{'type': 'text', 'text': tail}]
    inp = prep(content, [segf[k] for k in S], [segm[k] for k in S]); rec['C1std_out'] = gen(inp, 16); rec['C1std'] = first_int(rec['C1std_out']); del inp
    # ---- C0 uniform over whole video, matched frame count
    nfr = sum(len(seg_secs(k, dur)) for k in S)
    secs = sorted(set(int(x) + 0.5 for x in np.linspace(0, dur - 1, nfr)))
    rec['C0_nframes'] = len(secs)
    inp = prep([{'type': 'text', 'text': f"Question: {qq}\nBelow are frames uniformly sampled from the whole video."}, {'type': 'video'}, {'type': 'text', 'text': tail}],
               [frames_at(q['video'], secs)], [meta(secs, dur)])
    rec['C0_len'] = int(inp['input_ids'].shape[1]); rec['C0_out'] = gen(inp, 16); rec['C0'] = first_int(rec['C0_out']); del inp
    torch.cuda.empty_cache()
    rec['t_total'] = time.time() - t0
    json.dump(rec, open(outp + '.tmp', 'w'), indent=1); os.replace(outp + '.tmp', outp)
    print('done', q['qid'], 'gt', q['answer'], {c: rec.get(c) for c in ['C0', 'C1std', 'C1', 'C1m', 'C2', 'C3', 'C4in_qmid_10', 'C4in_qmid_25']}, 'S', len(S), '%.0fs' % rec['t_total'], flush=True)
print('ALL_DONE', flush=True)

