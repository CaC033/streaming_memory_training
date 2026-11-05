
"""memq3o.py: streaming engine for Qwen3-Omni-30B-A3B-Instruct (thinker only), same interface as memc / memc3 (Qwen3.5-9B).
All 48 decoder layers are full attention (no recurrent state): FULL = all layers, LT all 'full_attention', so LIN is empty in the stream scripts.
The stream is ONE 2-fps video; chunk k = the tokens of temporal patch k (1 s). Visual features: merger output replaces the video tokens and the
three deepstack features are added after decoder layers 0-2 at the video-token positions of the chunk being fed (as in the HF forward)."""
import os, json, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeForConditionalGeneration
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3-Omni-30B-A3B-Instruct'
LETTERS = 'ABCDE'; DEV = 'cuda'
proc = Qwen3OmniMoeProcessor.from_pretrained(MODEL)
_NG = int(os.environ.get('Q3O_GPUS', '1'))   # 2 = thinker decoder layers split over cuda:0 / cuda:1 (long offline prompts)
if _NG == 1: _DMAP = {'thinker': 'cuda:0', 'talker': 'cpu', 'code2wav': 'cpu'}
else:
    _DMAP = {'thinker.audio_tower': 0, 'thinker.visual': 0, 'thinker.model.embed_tokens': 0, 'thinker.model.rotary_emb': 0,
             'thinker.model.norm': 1, 'thinker.lm_head': 1, 'talker': 'cpu', 'code2wav': 'cpu'}
    for _i in range(48): _DMAP[f'thinker.model.layers.{_i}'] = 0 if _i < 20 else 1
_FULLM = Qwen3OmniMoeForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2',
                                                              device_map=_DMAP).eval()
model = _FULLM.thinker
for _p in model.parameters(): _p.requires_grad_(False)
lm = model.model
NL = model.config.text_config.num_hidden_layers
LT = ['full_attention'] * NL; FULL = list(range(NL))
VTOK = model.config.video_token_id; VSTART = model.config.vision_start_token_id; VEND = model.config.vision_end_token_id
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}
CAP = {'on': False, 'H': {}}
def _pre(mod, args, kwargs):
    if CAP['on']: CAP['H'][mod.layer_idx] = kwargs['hidden_states'][0].detach()
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
def build_cpu_q3o(arr, nC, text0):
    # ONE video of 2 * nC frames at 2 fps (temporal patch = 1 s = one chunk), as Qwen3-Omni sees a 2-fps video offline;
    # positions are then time-aligned (13 per second) exactly as in the official forward.
    content = [{'type': 'text', 'text': text0}, {'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
    pre, post = tmpl.split('@@Q@@')
    meta = VideoMetadata(total_num_frames=2 * nC, fps=2.0, frames_indices=list(range(2 * nC)), duration=nC, video_backend='decord')
    kw = dict(videos=[np.ascontiguousarray(arr[:2 * nC])], video_metadata=[meta], do_sample_frames=False, fps=2.0,
              size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = dict(proc(text=[pre], **kw)); inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    assert int(inp['video_grid_thw'][0, 0]) == nC, inp['video_grid_thw']
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC, kw=kw, pre=pre)
def build_gpu(B):
    inp = B['inp']; ids = inp['input_ids'][0]; grid = inp['video_grid_thw']; assert len(grid) == 1
    spg = torch.as_tensor(inp['video_second_per_grid'], dtype=torch.float32, device=DEV)
    pos, _ = model.get_rope_index(inp['input_ids'].to(DEV), None, grid.to(DEV), inp['attention_mask'].to(DEV), False, None, spg)
    t, h, w = [int(z) for z in grid[0]]; per = h * w // 4; vt = (ids == VTOK).nonzero().squeeze(1); assert len(vt) == t * per
    P = int((ids == VSTART).nonzero()[0]); vend = int((ids == VEND).nonzero()[0])
    spans = [(P if k == 0 else int(vt[k * per]), (vend + 1) if k == t - 1 else int(vt[(k + 1) * per])) for k in range(t)]
    return dict(ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, rows=h * w, hw=(h, w),
                post=B['post'], ev=B['ev'], ev_chunks=B['ev_chunks'], VC={})
def vis(S, k):
    if k not in S['VC']:
        r = S['rows']; pv = S['pv'][k * r:(k + 1) * r].to(DEV); g = torch.tensor([[1, S['hw'][0], S['hw'][1]]], device=DEV)
        with torch.no_grad(): vo = model.get_video_features(pv, g)
        S['VC'][k] = (vo.pooler_output.to(torch.bfloat16), [d.to(torch.bfloat16) for d in vo.deepstack_features])
    return S['VC'][k]
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK; kw = {}
    if m.any():
        fs = [vis(S, k) for k in ks]; e[0, m] = torch.cat([f[0] for f in fs], 0)
        kw = dict(visual_pos_masks=m[None], deepstack_visual_embeds=[torch.cat([f[1][j] for f in fs], 0) for j in range(len(fs[0][1]))])
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True, **kw).past_key_values
def maxpos(S, k): return int(S['pos'][:, :, :S['spans'][k][1]].max())
def answer(S, cache, mp, q, grad=False):
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    with torch.set_grad_enabled(grad):
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        lg = model.lm_head(h)[0].float()
        return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS]), h[0].float()
def queries(H, li, pos_ids, n=64):
    """q for n random tokens of the current chunk at layer li (post q_norm and RoPE); Qwen3-Omni q_proj has no output gate."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q = attn.q_norm(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim)).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    return q

