import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser()
ap.add_argument('--samples'); ap.add_argument('--videos'); ap.add_argument('--out'); ap.add_argument('--model')
ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', default=''); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--ckpt', default=''); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--black_evidence', action='store_true'); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--windows', default='2048,4096,8192,16384'); ap.add_argument('--dists', default='0,30,60,120,240,480')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
CH = args.chunk; WIN = [int(x) for x in args.windows.split(',')]; DISTS = [int(x) for x in args.dists.split(',')]
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model; DEV = 'cuda'
if args.ckpt:
    from peft import LoraConfig, get_peft_model
    for n, m in lm.named_modules():
        if n.endswith('linear_attn'):
            m.A_log.data = m.A_log.data.float(); m.dt_bias.data = m.dt_bias.data.float()
    _pm = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=r'.*linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)'))
    _sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)['model']
    _res = _pm.load_state_dict(_sd, strict=False)
    _miss = [k for k in _sd if k in set(_res.unexpected_keys)]
    print('loaded ckpt tensors', len(_sd), 'unexpected', len(_res.unexpected_keys), flush=True); assert not _res.unexpected_keys
    _pm.eval()
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
LETTERS = 'ABCDE'
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}
# ---- patch: let Gated DeltaNet continue its recurrent and conv state across multi-token chunks
GDN = type(lm.layers[[i for i, t in enumerate(LT) if t == 'linear_attention'][0]].linear_attn)
ORIG = GDN.forward
PATCH = {'on': True}
def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None):
    B, L, _ = hidden_states.shape
    if not (PATCH['on'] and cache_params is not None and cache_params.has_previous_state(self.layer_idx) and L > 1):
        return ORIG(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)
    layer = cache_params.layers[self.layer_idx]; Kc = self.conv_kernel_size
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states); a = self.in_proj_a(hidden_states)
    xin = torch.cat([layer.conv_states[..., 1:].to(mixed.dtype), mixed], -1)
    layer.conv_states.copy_(xin[..., -Kc:].to(layer.conv_states.dtype))
    mixed = F.silu(self.conv1d(xin)[..., Kc - 1:Kc - 1 + L]).transpose(1, 2)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(B, L, -1, self.head_k_dim); k = k.reshape(B, L, -1, self.head_k_dim); v = v.reshape(B, L, -1, self.head_v_dim)
    beta = b.sigmoid(); g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2); k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    o, last = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=layer.recurrent_states, output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.update_recurrent_state(last, self.layer_idx)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
    return self.out_proj(o)
GDN.forward = gdn_forward


def decode_sample(s):
    frames, times, ev = [], [], None; t0 = 0.0
    for seg in s['segments']:
        vr = VideoReader(f"{args.videos}/{seg['video']}.mp4", ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
        secs = np.arange(seg['start'] + 0.5, seg['end'], 1.0)
        idx = [min(n - 1, int(round(x * fps))) for x in secs]
        if not idx: continue
        arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
        arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        if seg['role'] == 'evidence':
            ev = (len(times), len(times) + len(idx))
            if args.black_evidence: arr = np.zeros_like(arr)
        frames.append(arr); times += [t0 + k for k in range(len(idx))]; t0 += len(idx)
    return np.concatenate(frames, 0), times, ev
def build(s):
    arr, times, ev = decode_sample(s); T = len(times)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vids = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    ids = inp['input_ids'][0]
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); grid = inp['video_grid_thw']
    ends, j = [], 0
    for g in grid: j += int(g[0]); ends.append(vend[j - 1])
    first_vs = int((ids == VSTART).nonzero()[0]); P = first_vs
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if k == 0 else ends[k - 1] + 1, ends[k] + 1) for k in range(len(chunks))]
    offs = np.cumsum([0] + grid.prod(-1).tolist())
    ev_chunks = sorted({k for k, c in enumerate(chunks) if any(ev[0] <= f < ev[1] for f in c)})
    return dict(chunks=chunks, ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, offs=offs, post=post, ev=ev, ev_chunks=ev_chunks, T=T)
VC = {}
@torch.no_grad()
def vis(S, k):
    if k not in VC:
        pv = S['pv'][S['offs'][k]:S['offs'][k + 1]].to(DEV); vo = model.model.get_video_features(pv, S['grid'][k:k + 1].to(DEV), return_dict=True)
        VC[k] = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    return VC[k]
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True).past_key_values
@torch.no_grad()
def answer(S, cache, maxpos, q):
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    e = model.get_input_embeddings()(sid[None]); p = (maxpos + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    lg = model.lm_head(lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1])[0].float()
    return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS]).log_softmax(0).cpu().numpy().round(4).tolist()
def keep_recent(kept, W):
    out, tot = [], 0
    for k, n in reversed(kept):
        if out and tot + n > W: break
        out.append((k, n)); tot += n
    return out[::-1]
def apply_keep(cache, all_chunks, keep, P):
    keepset = {k for k, _ in keep}; idx = [torch.arange(0, P, device=DEV)]; off = P
    for k, n in all_chunks:
        if k in keepset: idx.append(torch.arange(off, off + n, device=DEV))
        off += n
    idx = torch.cat(idx)
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]
ALL = json.load(open(args.samples)); PS = [int(x) for x in args.parts.split(',')] if args.parts else [args.part]
samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set()
if os.path.exists(args.out): done = {json.loads(l)['qid'] for l in open(args.out)}
fo = open(args.out, 'a')
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); VC.clear(); S = build(s); nC = len(S['chunks']); P = S['P']; q = s['question']
    ev_end_t = S['ev'][1]; ev_last = S['ev_chunks'][-1]
    asks = {}
    for d in DISTS:
        k = max(ev_last, math.ceil((ev_end_t + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    mp = lambda k: int(S['pos'][:, :, :S['spans'][k][1]].max())
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], n_chunks=nC, ev_chunks=S['ev_chunks'], tokens_per_chunk=S['spans'][1][1] - S['spans'][1][0], res={})
    c0 = fwd(S, 0, P, None)
    rec['res']['text_only'] = answer(S, copy.deepcopy(c0), int(S['pos'][:, :, :P].max()), q)
    cE = copy.deepcopy(c0)
    for k in S['ev_chunks']: cE = fwd(S, *S['spans'][k], cE, [k])
    rec['res']['evidence_only'] = answer(S, cE, mp(S['ev_chunks'][-1]), q); del cE
    cA = copy.deepcopy(c0); cB = {W: copy.deepcopy(c0) for W in WIN}; allc = {W: [] for W in WIN}
    for k in range(nC):
        a, b = S['spans'][k]
        cA = fwd(S, a, b, cA, [k])
        for W in WIN:
            cB[W] = fwd(S, a, b, cB[W], [k]); allc[W].append((k, b - a))
            keep = keep_recent(allc[W], W)
            if len(keep) < len(allc[W]): apply_keep(cB[W], allc[W], keep, P); allc[W] = keep
        for d in asks.get(k, []):
            r = rec['res'].setdefault(str(d), {})
            r['full'] = answer(S, copy.deepcopy(cA), mp(k), q)
            for W in WIN:
                r[f'win{W}_carry'] = answer(S, copy.deepcopy(cB[W]), mp(k), q)
                cC = copy.deepcopy(c0)
                for kk, _n in allc[W]: cC = fwd(S, *S['spans'][kk], cC, [kk])
                r[f'win{W}_reset'] = answer(S, cC, mp(k), q); del cC
                r[f'win{W}_ev_in'] = int(all(e in {kk for kk, _ in allc[W]} for e in S['ev_chunks']))
    rec['sec'] = round(time.time() - t0, 1); rec['mem_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    fo.write(json.dumps(rec) + '\n'); fo.flush(); del cA, cB; torch.cuda.empty_cache()
    print(s['qid'], 'chunks', nC, 'tok/chunk', rec['tokens_per_chunk'], 'sec', rec['sec'], 'mem', rec['mem_GB'], flush=True)
print('ALL_DONE', flush=True)

