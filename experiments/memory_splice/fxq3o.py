
s = open('memq3o.py').read()
old_bg = s[s.index("def build_gpu(B):"):s.index("@torch.no_grad()\ndef fwd(")]
new_bg = r"""def build_cpu_q3o(arr, nC, text0):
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
"""
s = s.replace(old_bg, new_bg)
s = s.replace("Video chunks are separate 2-frame videos (one temporal patch), as for Qwen3.5.", "The stream is ONE 2-fps video; chunk k = the tokens of temporal patch k (1 s).")
open('memq3o.py', 'w').write(s); print('ok')

