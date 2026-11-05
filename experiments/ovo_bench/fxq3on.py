
s = open('lvb_q3o_native.py').read()
old = "    with torch.no_grad(): out = model(**inp, use_cache=True, use_audio_in_video=aud is not None, logits_to_keep=1)\n    cache = out.past_key_values; mp = int(L - 1 + model.rope_deltas.reshape(-1)[0]); S = dict(post=post); t1 = time.time()\n"
assert s.count(old) == 1
new = """    with torch.no_grad():   # same as the HF thinker forward, but the vision tower runs one temporal patch at a time (768 frames at once OOM)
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
        out = lm(inputs_embeds=e, position_ids=pos, use_cache=True, visual_pos_masks=vm[None], deepstack_visual_embeds=[torch.cat(x_, 0) for x_ in ds])
        del e, fe, ds
    cache = out.past_key_values; mp = int(pos.max()); S = dict(post=post); t1 = time.time()
"""
s = s.replace(old, new)
open('lvb_q3o_native.py', 'w').write(s); print('ok')

