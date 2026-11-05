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


from transformers.cache_utils import DynamicCache
VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
NL = len(lm.layers)

@torch.no_grad()
def score_kv(inputs):
    ids = inputs['input_ids'][0]
    prober.vidx = (ids == VTOK).nonzero().squeeze(1)
    last = int((ids == VEND).nonzero().max()); prober.pidx = torch.arange(last + 1, len(ids), device=ids.device)
    prober.res = {}; prober.active = True
    out = model.model(**inputs, use_cache=True); prober.active = False
    sc = torch.stack([prober.res[l] for l in LAYERS]).numpy()
    K = [out.past_key_values.layers[l].keys.cpu() for l in range(NL)]
    V = [out.past_key_values.layers[l].values.cpu() for l in range(NL)]
    pos, _ = model.model.get_rope_index(inputs['input_ids'], None, inputs['video_grid_thw'], attention_mask=inputs['attention_mask'])
    return sc, K, V, pos

def block_indices(ids, keep_video_local, t_first):
    """token indices (in this per-segment sequence) of the segment block: first timestamp text, then per group
    [vision_start, kept video tokens, vision_end] and the timestamp text between groups"""
    ids_l = ids.tolist(); vs = [i for i, t in enumerate(ids_l) if t == VSTART]; ve = [i for i, t in enumerate(ids_l) if t == VEND]
    ts = f"<{t_first:.1f} seconds>"; n_ts = None
    for n in range(2, 16):
        if proc.tokenizer.decode(ids_l[vs[0] - n:vs[0]]).endswith(ts): n_ts = n; break
    assert n_ts is not None, (ts, proc.tokenizer.decode(ids_l[vs[0] - 16:vs[0]]))
    vid_pos = [i for i, t in enumerate(ids_l) if t == VTOK]
    keep_set = set(vid_pos[j] for j in np.nonzero(keep_video_local)[0])
    idx = list(range(vs[0] - n_ts, vs[0]))
    for g in range(len(vs)):
        idx.append(vs[g]); idx += [i for i in range(vs[g] + 1, ve[g]) if i in keep_set]; idx.append(ve[g])
        if g + 1 < len(vs): idx += list(range(ve[g] + 1, vs[g + 1]))
    return torch.tensor(idx, device=DEV), vs[0]

def rope_shift(K, delta):
    pid = torch.full((3, 1, 1), int(delta), device=DEV, dtype=torch.long)
    cos, sin = lm.rotary_emb(K, pid)          # (1,1,hd)
    cos = cos.unsqueeze(1).float(); sin = sin.unsqueeze(1).float(); Kf = K.float()
    return (Kf * cos + rotate_half(Kf) * sin).to(K.dtype)

@torch.no_grad()
def decode_from_cache(Kc, Vc, tail_ids, tail_pos, max_new=16):
    cache = DynamicCache()
    for l in range(NL): cache.update(Kc[l], Vc[l], l)
    Lc = Kc[0].shape[2]; T = tail_ids.shape[1]; pkv = cache
    temb = model.model.get_input_embeddings()(tail_ids)
    for j in range(T):   # one token at a time: avoids the FA2 packed-sequence path for multi-token queries with offset positions
        out = lm(inputs_embeds=temb[:, j:j+1], position_ids=tail_pos[:, :, j:j+1], past_key_values=pkv, use_cache=True,
                 cache_position=torch.tensor([Lc + j], device=DEV))
        pkv = out.past_key_values
    h = out.last_hidden_state[:, -1]; cur = int(tail_pos.max()); toks = []
    for step in range(max_new):
        nt = int(model.lm_head(h).argmax(-1).item())
        if nt in EOS: break
        toks.append(nt); cur += 1
        te = model.model.get_input_embeddings()(torch.tensor([[nt]], device=DEV))
        out = lm(inputs_embeds=te, position_ids=torch.full((3, 1, 1), cur, device=DEV, dtype=tail_pos.dtype), past_key_values=pkv, use_cache=True,
                 cache_position=torch.tensor([Lc + T + step], device=DEV))
        pkv = out.past_key_values; h = out.last_hidden_state[:, -1]
    return proc.tokenizer.decode(toks, skip_special_tokens=True).strip()

checked = False
for q in Q:
    outp = os.path.join(args.out, 'raw', q['qid'] + '.json')
    if os.path.exists(outp): print('skip', q['qid'], flush=True); continue
    t0 = time.time(); rec = dict(qid=q['qid'], qtype=q['qtype'], gt=q['answer'], gpu=torch.cuda.get_device_name(0))
    dur = duration(q['video']); E, D, S = build_segments(q, dur); rec.update(E=E, D=D, S=S); qq = q['question']
    segf = {k: frames_at(q['video'], seg_secs(k, dur)) for k in S}; segm = {k: meta(seg_secs(k, dur), dur) for k in S}
    def rng_lab(k): return f"{mmss(k*SEG)}-{mmss(min((k+1)*SEG, dur))}"
    # C1 layout ids/positions (no vision encoding needed)
    head_txt = f"Question: {qq}\nBelow are {len(S)} short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."
    tail = f"Question: {qq}\nAnswer with a single integer only."
    content = [{'type': 'text', 'text': head_txt}]
    for i, k in enumerate(S): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
    content += [{'type': 'text', 'text': tail}]
    c1 = prep(content, [segf[k] for k in S], [segm[k] for k in S])
    c1ids = c1['input_ids']; c1pos, _ = model.model.get_rope_index(c1ids, None, c1['video_grid_thw'], attention_mask=c1['attention_mask'])
    ids_l = c1ids[0].tolist(); c1vs = [i for i, t in enumerate(ids_l) if t == VSTART]; c1ve = [i for i, t in enumerate(ids_l) if t == VEND]
    G = c1['video_grid_thw'][:, 0].tolist(); first_vs_c1 = [c1vs[sum(G[:i])] for i in range(len(S))]
    tail_idx = torch.arange(c1ve[-1] + 1, len(ids_l), device=DEV); tail_ids = c1ids[:, tail_idx]; tail_pos = c1pos[:, :, tail_idx]
    pre_txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': head_txt}]}], tokenize=False, add_generation_prompt=False)
    pre_txt = pre_txt[:pre_txt.rfind(head_txt) + len(head_txt)]
    ptoks = proc.tokenizer(pre_txt)['input_ids']; H = 0
    while H < len(ptoks) and ptoks[H] == ids_l[H]: H += 1
    assert H >= len(ptoks) - 1, ('header prefix mismatch', H, len(ptoks))
    hout = lm(inputs_embeds=model.model.get_input_embeddings()(c1ids[:, :H]), position_ids=c1pos[:, :, :H], use_cache=True)
    HK = [hout.past_key_values.layers[l].keys for l in range(NL)]; HV = [hout.past_key_values.layers[l].values for l in range(NL)]
    if not checked:
        with torch.no_grad():
            c1g = gen(c1, 16)
            emb_full = model.model.get_input_embeddings()(c1ids)
            ve, dsf = model.model.get_video_features(c1['pixel_values_videos'], c1['video_grid_thw'])
            vm = c1ids == VTOK; emb_full[vm] = torch.cat(ve, 0).to(emb_full.dtype)
            P = int(tail_idx[0])
            pout = lm(inputs_embeds=emb_full[:, :P], position_ids=c1pos[:, :, :P], visual_pos_masks=vm[:, :P], deepstack_visual_embeds=dsf, use_cache=True)
            PK = [pout.past_key_values.layers[l].keys for l in range(NL)]; PV = [pout.past_key_values.layers[l].values for l in range(NL)]
            c1kv = decode_from_cache(PK, PV, tail_ids, tail_pos)
            rec['equiv_check'] = dict(c1_generate=c1g, c1_cache_tail=c1kv, equal=(c1g == c1kv)); print('EQUIV_CHECK', c1g, '|', c1kv, flush=True)
            del emb_full, ve, dsf, pout, PK, PV
    del c1, hout
    # per-segment passes with KV
    segs = {}
    for mode in ['q', 'g']:
        for i, k in enumerate(S):
            if mode == 'q':
                content = [{'type': 'text', 'text': f"Question: {qq}\nThe video below is one 30-second clip ({rng_lab(k)}) taken from a much longer video."}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}"}]
            else:
                content = [{'type': 'text', 'text': "The video below is one 30-second clip taken from a much longer video."}, {'type': 'video'}, {'type': 'text', 'text': "Describe this clip."}]
            inp = prep(content, [segf[k]], [segm[k]])
            sc, K, V, pos = score_kv(inp)
            segs[(mode, k)] = dict(ids=inp['input_ids'][0], sc=sc, K=K, V=V, pos=pos, t_first=float(seg_secs(k, dur)[0] - 0.5 + 0.5))
            del inp
    def assemble(mode, policy, r, extra_shift=0):
        Kc = [[HK[l]] for l in range(NL)]; Vc = [[HV[l]] for l in range(NL)]; nkeep = 0
        rng = np.random.default_rng(int(hashlib.md5((q['qid'] + policy + str(r)).encode()).hexdigest()[:8], 16))
        for i, k in enumerate(S):
            s = segs[(mode, k)]; n = s['sc'].shape[1]; kk = n if r >= 1 else max(1, math.ceil(r * n))
            if policy == 'rand': sel = rng.choice(n, kk, replace=False)
            else: sel = np.argsort(-s['sc'][[2, 3, 4]].mean(0))[:kk]
            keep_local = np.zeros(n, dtype=bool); keep_local[sel] = True; nkeep += kk
            ts_first = (seg_secs(k, dur)[0] - 0.5 + seg_secs(k, dur)[1] - 0.5) / 2
            idx, vs0 = block_indices(s['ids'], keep_local, ts_first)
            delta = int(c1pos[0, 0, first_vs_c1[i]]) - int(s['pos'][0, 0, vs0]) + extra_shift
            for l in range(NL):
                idc = idx.cpu()
                Kc[l].append(rope_shift(s['K'][l][:, :, idc].to(DEV), delta)); Vc[l].append(s['V'][l][:, :, idc].to(DEV))
        Kc = [torch.cat(x, 2) for x in Kc]; Vc = [torch.cat(x, 2) for x in Vc]
        if extra_shift:
            Kc = [torch.cat([rope_shift(x[:, :, :H], extra_shift), x[:, :, H:]], 2) for x in Kc]
        return Kc, Vc, nkeep
    for mode, policy, r in [('q', 'qmid', 0.10), ('q', 'qmid', 0.25), ('q', 'qmid', 1.0), ('q', 'rand', 0.10), ('g', 'gmid', 0.10), ('g', 'gmid', 1.0)]:
        Kc, Vc, nk = assemble(mode, policy, r)
        name = f"C4kv_{'q' if mode=='q' else 'g'}{policy}_{int(r*100)}"
        o = decode_from_cache(Kc, Vc, tail_ids, tail_pos); rec[name + '_out'] = o; rec[name] = first_int(o); rec[name + '_len'] = int(Kc[0].shape[2]); rec[name + '_nvis'] = nk
        if not checked and policy == 'qmid' and r == 1.0:
            Kc2, Vc2, _ = assemble(mode, policy, r, extra_shift=500)
            o2 = decode_from_cache(Kc2, Vc2, tail_ids, tail_pos + 500)
            rec['shift_check'] = dict(base=o, shifted=o2, equal=(o == o2)); checked = True
            print('SHIFT_CHECK', o, '|', o2, flush=True); del Kc2, Vc2
        del Kc, Vc
    del segs, HK, HV; torch.cuda.empty_cache()
    rec['t_total'] = time.time() - t0
    json.dump(rec, open(outp + '.tmp', 'w'), indent=1); os.replace(outp + '.tmp', outp)
    print('done', q['qid'], 'gt', q['answer'], {k_: v_ for k_, v_ in rec.items() if k_.startswith('C4kv') and not k_.endswith(('_out', '_len', '_nvis'))}, '%.0fs' % rec['t_total'], flush=True)
print('ALL_DONE', flush=True)

