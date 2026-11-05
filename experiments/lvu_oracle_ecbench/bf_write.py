import os, sys, json, glob, time, argparse
import numpy as np, torch, torch.nn.functional as F, cv2, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--fps', type=float, default=2.0)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--check', action='store_true'); args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model; DEV = 'cuda'
LT = model.config.text_config.layer_types; LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
GDN = type(lm.layers[LIN[0]].linear_attn); ORIG = GDN.forward
REC = {'on': False, 'drift': {}, 'absdrift': {}, 'beta': {}, 'resid': {}}
def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None):
    B, L, _ = hidden_states.shape
    if not (cache_params is not None and cache_params.has_previous_state(self.layer_idx) and L > 1):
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
    S0 = layer.recurrent_states
    o, last = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=S0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    if REC['on']:
        s0 = S0.float().flatten(2); s1 = last.float().flatten(2); d = (s1 - s0).norm(dim=-1)[0]
        REC['drift'][self.layer_idx] = (d / (s0.norm(dim=-1)[0] + 1e-6)).cpu().numpy(); REC['absdrift'][self.layer_idx] = d.cpu().numpy()
        REC['beta'][self.layer_idx] = beta.float().mean(1)[0].cpu().numpy()
        # residual of the first token against the incoming state: how much of the new input the old state cannot predict
        kn = F.normalize(k.float(), dim=-1); pred = torch.einsum('bhkv,blhk->blhv', S0.float(), kn)
        REC['resid'][self.layer_idx] = ((v.float() - pred).norm(dim=-1) / (v.float().norm(dim=-1) + 1e-6)).mean(1)[0].cpu().numpy()
    cache_params.update_recurrent_state(last, self.layer_idx)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
    return self.out_proj(o)
GDN.forward = gdn_forward

meta = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob('data/breakfast/data/*.parquet'))]).drop_duplicates('video_path')
meta = meta[meta.camera == 'cam01']; meta = meta[meta.video_path.apply(lambda p: os.path.exists('data/breakfast/' + p))]
if args.limit: meta = meta.head(args.limit)
print('videos', len(meta), flush=True)

def read_frames(path, fps_out):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); frames = []
    step = fps / fps_out; want = set(int(round(i * step)) for i in range(int(n / step)))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i in want: frames.append((i, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        i += 1
    if len(frames) % 2: frames = frames[:-1]
    return fps, n, [f for _, f in frames], [j for j, _ in frames]

@torch.no_grad()
def run(row):
    fps, n, frames, idx = read_frames('data/breakfast/' + row.video_path, args.fps)
    dur = n / fps
    content = [{'type': 'text', 'text': 'The following is a video.'}, {'type': 'video'}]
    txt = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    vm = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=idx, duration=dur, video_backend='opencv')
    inp = proc(text=[txt], videos=[np.stack(frames)], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    ids = inp['input_ids'][0].to(DEV)
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vo = model.model.get_video_features(inp['pixel_values_videos'].to(DEV), inp['video_grid_thw'].to(DEV), return_dict=True)
    ve = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    emb = model.get_input_embeddings()(ids[None]); vm_ = ids == VTOK; emb[0, vm_] = ve
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); vs = (ids == VSTART).nonzero().squeeze(1).tolist()
    P = vs[0]
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if j == 0 else vend[j - 1] + 1, vend[j] + 1) for j in range(len(vend))]
    npair = len(spans); tok_per = int(vm_.sum()) // npair
    pair_emb = ve.float().view(npair, tok_per, -1).mean(1)
    feat_diff = np.r_[np.nan, (1 - F.cosine_similarity(pair_emb[1:], pair_emb[:-1], dim=-1)).cpu().numpy()]
    fr = np.stack(frames).astype(np.float32); pix = np.abs(fr[1::2] - fr[0::2]).mean((1, 2, 3))   # within-pair
    pix_between = np.r_[np.nan, np.abs(fr[2::2] - fr[1:-1:2]).mean((1, 2, 3))]
    out = lm(inputs_embeds=emb[:, :P], position_ids=pos[:, :, :P], use_cache=True); cache = out.past_key_values
    D = np.zeros((npair, len(LIN), 32), np.float32); A = D.copy(); Bt = D.copy(); Rs = D.copy()
    REC['on'] = True
    for j, (a, b) in enumerate(spans):
        out = lm(inputs_embeds=emb[:, a:b], position_ids=pos[:, :, a:b], past_key_values=cache, use_cache=True); cache = out.past_key_values
        for li, L in enumerate(LIN):
            D[j, li] = REC['drift'][L]; A[j, li] = REC['absdrift'][L]; Bt[j, li] = REC['beta'][L]; Rs[j, li] = REC['resid'][L]
    REC['on'] = False
    t_pair = np.array([(idx[2 * j] + idx[2 * j + 1]) / 2 for j in range(npair)])   # frame index at pair centre (original fps)
    np.savez_compressed(os.path.join(args.out, row.video + '.npz'), drift=D, absdrift=A, beta=Bt, resid=Rs, feat_diff=feat_diff, pix_within=pix, pix_between=pix_between,
                        t_pair_frame=t_pair, fps=fps, n_frames=n, tok_per_pair=tok_per, labels=json.dumps([dict(x) for x in row.labels], default=int))
    return npair, tok_per

t0 = time.time()
for _, row in meta.iterrows():
    if os.path.exists(os.path.join(args.out, row.video + '.npz')): continue
    npair, tp = run(row); torch.cuda.empty_cache()
    print('done', row.video, 'pairs', npair, 'tok/pair', tp, '%.0fs' % (time.time() - t0), flush=True)
    if args.check: break
print('ALL_DONE', flush=True)
