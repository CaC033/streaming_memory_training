import os, sys, json, time, copy, argparse, re
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--videos'); ap.add_argument('--mcq'); args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model; DEV = 'cuda'; VTOK = model.config.video_token_id
LT = model.config.text_config.layer_types; LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in 'ABCD'}
GDN = type(lm.layers[LIN[0]].linear_attn); ORIG = GDN.forward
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
    o, last = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=layer.recurrent_states, output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.update_recurrent_state(last, self.layer_idx)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
    return self.out_proj(o)
GDN.forward = gdn_forward
Q = [json.loads(l) for l in open(args.mcq)]
for vid in json.load(open(args.videos)):
    outp = os.path.join(args.out, vid + '.json')
    if os.path.exists(outp): continue
    t0 = time.time(); arr = np.load(f'data/frames768/{vid}.npy'); info = json.load(open(f'data/frames768/{vid}.json')); dur = info['duration']; secs = info['secs']
    content = [{'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vm = VideoMetadata(total_num_frames=int(dur * 10), fps=10.0, frames_indices=[int(s * 10) for s in secs], duration=dur, video_backend='torchcodec')
    with torch.no_grad():
        inp = proc(text=[pre], videos=[arr], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
        pos, _ = model.model.get_rope_index(inp['input_ids'], inp['mm_token_type_ids'], None, inp['video_grid_thw'], attention_mask=inp['attention_mask'])
        emb = model.get_input_embeddings()(inp['input_ids']); vo = model.model.get_video_features(inp['pixel_values_videos'], inp['video_grid_thw'], return_dict=True)
        emb[inp['input_ids'] == VTOK] = torch.cat(list(vo.pooler_output), 0).to(emb.dtype); del vo
        out = lm(inputs_embeds=emb, position_ids=pos, use_cache=True); cache = out.past_key_values; mp = int(pos.max()); ntok = int(inp['input_ids'].shape[1]); del emb, inp, out
        res = []
        for q in [q for q in Q if q['video'] == vid]:
            sid = torch.tensor(proc.tokenizer.encode(q['question'] + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
            e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            h = lm(inputs_embeds=e, position_ids=p, past_key_values=copy.deepcopy(cache), use_cache=True).last_hidden_state[:, -1]
            lg = model.lm_head(h)[0].float(); lp = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().tolist()
            res.append(dict(uid=q['uid'], answer=q['answer'], logprobs=lp, qtype=q['qtype'], a=q['a'], b=q['b'], duration=dur, vtype=q['vtype']))
    del cache; torch.cuda.empty_cache()
    json.dump(dict(video=vid, n_tokens=ntok, t=time.time() - t0, results=res), open(outp + '.tmp', 'w')); os.replace(outp + '.tmp', outp)
    acc = np.mean([int(np.argmax(r['logprobs'])) == 'ABCD'.index(r['answer']) for r in res]) if res else float('nan')
    print('done', vid, 'q', len(res), 'acc %.2f' % acc, 'tokens', ntok, '%.0fs' % (time.time() - t0), flush=True)
print('ALL_DONE', flush=True)
