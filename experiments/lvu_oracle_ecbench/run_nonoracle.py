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


YES = sorted({proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes', ' yes', ' Yes', 'YES']})
NO = sorted({proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ['no', 'No', ' no', ' No', 'NO']})
print('YES ids', YES, 'NO ids', NO, flush=True)
MAXSEG = 32; C0D = 768

@torch.no_grad()
def p_yes(inputs):
    h = model.model(**inputs).last_hidden_state[:, -1]
    lg = model.lm_head(h)[0].float()
    ly = torch.logsumexp(lg[YES], 0); ln = torch.logsumexp(lg[NO], 0)
    return float(torch.sigmoid(ly - ln))

def layout_answer(qq, segs, segf, segm, rng_lab, qfirst=True):
    head_txt = (f"Question: {qq}\n" if qfirst else "") + "Below are short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."
    content = [{'type': 'text', 'text': head_txt}]
    for i, k in enumerate(segs): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
    content += [{'type': 'text', 'text': f"Question: {qq}\nAnswer with a single integer only."}]
    inp = prep(content, [segf[k] for k in segs], [segm[k] for k in segs]); L = int(inp['input_ids'].shape[1])
    o = gen(inp, 16); del inp; torch.cuda.empty_cache(); return o, L

def uniform_answer(qq, allfr, allsec, dur, n, qfirst=True):
    n = min(n, len(allsec)); idx = sorted(set(np.linspace(0, len(allsec) - 1, n).round().astype(int).tolist()))
    if len(idx) % 2: idx = idx[:-1] if len(idx) > 2 else idx
    fr = np.stack([allfr[i] for i in idx]); secs = [allsec[i] for i in idx]
    intro = (f"Question: {qq}\n" if qfirst else "") + "Below are frames uniformly sampled from the whole video."
    inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nAnswer with a single integer only."}], [fr], [meta(secs, dur)])
    L = int(inp['input_ids'].shape[1]); o = gen(inp, 16); del inp; torch.cuda.empty_cache(); return o, L, len(idx)

for q in Q:
    outp = os.path.join(args.out, 'raw', q['qid'] + '.json')
    if os.path.exists(outp): print('skip', q['qid'], flush=True); continue
    t0 = time.time(); rec = dict(qid=q['qid'], qtype=q['qtype'], gt=q['answer'], question=q['question'], video=q['video'], gpu=torch.cuda.get_device_name(0))
    dur = duration(q['video']); E, D, S = build_segments(q, dur); qq = q['question']
    nseg = int(math.ceil(dur / SEG)); allk = [k for k in range(nseg) if len(seg_secs(k, dur)) >= 2]
    rec.update(duration=dur, E=E, D=D, S_oracle=S, n_segments=len(allk))
    def rng_lab(k): return f"{mmss(k*SEG)}-{mmss(min((k+1)*SEG, dur))}"
    segf, segm, pys = {}, {}, {}
    for k in allk:
        segf[k] = frames_at(q['video'], seg_secs(k, dur)); segm[k] = meta(seg_secs(k, dur), dur)
        intro = f"Question: {qq}\nThe video below is one 30-second clip ({rng_lab(k)}) taken from a much longer video."
        inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nDoes this clip contain anything relevant to answering the question? Answer yes or no."}], [segf[k]], [segm[k]])
        pys[k] = p_yes(inp); del inp
    rec['t_score'] = time.time() - t0
    rec['p_yes'] = {str(k): round(v, 4) for k, v in pys.items()}
    order = sorted(allk, key=lambda k: -pys[k])
    thr = [k for k in order if pys[k] > 0.5][:MAXSEG] or order[:1]
    top = order[:min(2 * len(E), MAXSEG)]
    rec['N_thr_segs'] = sorted(thr); rec['N_top_segs'] = sorted(top); rec['n_pos_over_0.5'] = sum(1 for k in allk if pys[k] > 0.5)
    o, L = layout_answer(qq, sorted(thr), segf, segm, rng_lab); rec.update(N_thr_out=o, N_thr=first_int(o), N_thr_len=L)
    o, L = layout_answer(qq, sorted(top), segf, segm, rng_lab); rec.update(N_top_out=o, N_top=first_int(o), N_top_len=L)
    for k in S:
        if k not in segf: segf[k] = frames_at(q['video'], seg_secs(k, dur)); segm[k] = meta(seg_secs(k, dur), dur)
    o, L = layout_answer(qq, S, segf, segm, rng_lab); rec.update(C1noN_out=o, C1noN=first_int(o), C1noN_len=L)
    allsec = [s for k in allk for s in seg_secs(k, dur)]; allfr = [f for k in allk for f in segf[k]]
    o, L, n = uniform_answer(qq, allfr, allsec, dur, C0D, qfirst=False); rec.update(C0d_std_out=o, C0d_std=first_int(o), C0d_std_len=L, C0d_nframes=n)
    o, L, n = uniform_answer(qq, allfr, allsec, dur, C0D, qfirst=True); rec.update(C0d_q_out=o, C0d_q=first_int(o), C0d_q_len=L)
    nthr_frames = sum(len(seg_secs(k, dur)) for k in thr)
    o, L, n = uniform_answer(qq, allfr, allsec, dur, nthr_frames, qfirst=True); rec.update(C0m_out=o, C0m=first_int(o), C0m_len=L, C0m_nframes=n)
    del segf, allfr; torch.cuda.empty_cache()
    rec['t_total'] = time.time() - t0
    json.dump(rec, open(outp + '.tmp', 'w'), indent=1); os.replace(outp + '.tmp', outp)
    print('done', q['qid'], 'gt', q['answer'], {c_: rec[c_] for c_ in ['N_thr', 'N_top', 'C1noN', 'C0d_std', 'C0d_q', 'C0m']},
          'nseg', len(allk), 'thr', len(thr), 'pos>0.5', rec['n_pos_over_0.5'], '%.0fs' % rec['t_total'], flush=True)
print('ALL_DONE', flush=True)

