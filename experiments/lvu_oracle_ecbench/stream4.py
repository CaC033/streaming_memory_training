import os, sys, json, re, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata

ap = argparse.ArgumentParser()
ap.add_argument('--mcq'); ap.add_argument('--videos'); ap.add_argument('--out'); ap.add_argument('--model'); ap.add_argument('--frames')
ap.add_argument('--chunk', type=int, default=32); ap.add_argument('--step', type=int, default=2); ap.add_argument('--K', type=int, default=10)
ap.add_argument('--dists', default='0,600,1800,end'); ap.add_argument('--max_ev', type=int, default=60)
ap.add_argument('--check', action='store_true'); ap.add_argument('--check_chunks', type=int, default=6)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
CH, ST, K = args.chunk, args.step, args.K
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model; DEV = 'cuda'
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
LET = {L: sorted({t for t in [proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]]}) for L in 'ABCD'}
print('full-attention layers', FULL, 'letter ids', LET, flush=True)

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

def mmss(s): s = int(s); return f"{s//60:02d}:{s%60:02d}"
def load_frames(video):
    return np.load(os.path.join(args.frames, video + '.npy'), mmap_mode='r'), json.load(open(os.path.join(args.frames, video + '.json')))
def build(video, nchunks_max=None):
    arr, info = load_frames(video); dur = float(info['duration'])
    chunks = []
    for c0 in range(0, int(dur), CH):
        secs = [s + 0.5 for s in range(c0, min(c0 + CH, int(dur)), ST)]
        if len(secs) % 2: secs = secs[:-1]
        if len(secs) < 2: break
        chunks.append(secs)
    if nchunks_max: chunks = chunks[:nchunks_max]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vids = [np.ascontiguousarray(arr[[int(s) for s in secs]]) for secs in chunks]
    metas = [VideoMetadata(total_num_frames=int(dur), fps=1.0, frames_indices=[int(s) for s in secs], duration=dur, video_backend='torchcodec') for secs in chunks]
    inp = proc(text=[pre], videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    ids = inp['input_ids'][0]
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); pairs = len(chunks[0]) // 2
    grid = inp['video_grid_thw']; npairs = [int(g[0]) for g in grid]
    ends, j = [], 0
    for n in npairs: j += n; ends.append(vend[j - 1])
    first_vs = int((ids == VSTART).nonzero()[0]); P = first_vs
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if k == 0 else ends[k - 1] + 1, ends[k] + 1) for k in range(len(chunks))]
    assert spans[-1][1] == len(ids) or all(int(t) not in (VTOK,) for t in ids[spans[-1][1]:]), 'trailing'
    rows = (grid.prod(-1)).tolist(); offs = np.cumsum([0] + rows)
    return dict(dur=dur, chunks=chunks, ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, offs=offs, post=post,
                tail=ids[spans[-1][1]:].tolist())

VCACHE = {}
@torch.no_grad()
def vis(S, k):
    if k not in VCACHE:
        pv = S['pv'][S['offs'][k]:S['offs'][k + 1]].to(DEV); vo = model.model.get_video_features(pv, S['grid'][k:k + 1].to(DEV), return_dict=True)
        VCACHE[k] = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    return VCACHE[k]
@torch.no_grad()
def embed_span(S, a, b, ks=()):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None])
    m = ids == VTOK
    if m.any():
        e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return e
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    out = lm(inputs_embeds=embed_span(S, a, b, ks), position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True)
    return out.past_key_values, out.last_hidden_state[:, -1]
def suffix_ids(question):
    txt = '\n' + question + "\nAnswer with the option's letter from the given choices directly." + S_POST[0]
    return torch.tensor(proc.tokenizer.encode(txt, add_special_tokens=False), device=DEV)
S_POST = ['']
@torch.no_grad()
def answer(cache, maxpos, sid):
    e = model.get_input_embeddings()(sid[None]); p = (maxpos + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    h = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    lg = model.lm_head(h)[0].float(); s = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD'])
    return s.log_softmax(0).cpu().numpy()
def evict(cur, keep_ids, P):
    # cache layout is [prefix 0..P) + chunks in `cur` (in order); keep the prefix and chunks whose id is in keep_ids
    idx = [torch.arange(0, P, device=DEV)]; off = P
    for k, n in cur:
        if k in keep_ids: idx.append(torch.arange(off, off + n, device=DEV))
        off += n
    return idx

if args.check:
    vid = args.videos.split(',')[0]; S = build(vid, args.check_chunks); S_POST[0] = S['post']; VCACHE.clear()
    print('prefix tail', repr(proc.tokenizer.decode(S['ids'][max(0, S['P'] - 12):S['P']].tolist())), '| chunk0 head', repr(proc.tokenizer.decode(S['ids'][S['P']:S['P'] + 8].tolist())),
          '| spans', S['spans'][:3], 'n tokens', len(S['ids']), 'tail', S['tail'], flush=True)
    q = 'What is shown in the video?\n(A) a cat\n(B) a car\n(C) a city\n(D) a person'; sid = suffix_ids(q); n = len(S['ids'])
    allk = list(range(len(S['chunks'])))
    # (iv) model's own forward on processor inputs vs our manual one-shot
    full_ids = torch.cat([S['ids'], sid]); maxpos = int(S['pos'].max())
    e = torch.cat([embed_span(S, 0, n, allk), model.get_input_embeddings()(sid[None])], 1)
    p = torch.cat([S['pos'], (maxpos + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)], 2)
    with torch.no_grad():
        h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state[:, -1]
        lg_manual = model.lm_head(h)[0].float()
        mm = torch.zeros(1, len(full_ids), dtype=torch.long); mm[0, :n] = (S['ids'] == VTOK).long().cpu() * 2
        ref = model(input_ids=full_ids[None], attention_mask=torch.ones(1, len(full_ids), dtype=torch.long, device=DEV), pixel_values_videos=S['pv'].to(DEV), video_grid_thw=S['grid'].to(DEV),
                    mm_token_type_ids=mm.to(DEV), logits_to_keep=1).logits[0, -1].float()
    print('CHECK manual one-shot vs model forward: max|dlogit| %.4f argmax %s %s' % ((lg_manual - ref).abs().max(), int(lg_manual.argmax()), int(ref.argmax())), flush=True)
    one = torch.stack([torch.logsumexp(lg_manual[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy()
    for on in [True, False]:
        PATCH['on'] = on; cache = None
        cache, _ = fwd(S, 0, S['P'], cache)
        for k in allk: cache, _ = fwd(S, S['spans'][k][0], S['spans'][k][1], cache, [k])
        lp = answer(cache, maxpos, sid)
        print('CHECK chunked (patch=%s) vs one-shot: letter logprobs %s vs %s, max diff %.4f' % (on, np.round(lp, 3), np.round(one, 3), np.abs(lp - one).max()), flush=True)
    PATCH['on'] = True
    sys.exit(0)

Q = [json.loads(l) for l in open(args.mcq)]
dists = args.dists.split(',')
for vid in args.videos.split(','):
    outp = os.path.join(args.out, vid + '.json')
    if os.path.exists(outp): print('skip', vid, flush=True); continue
    t0 = time.time(); VCACHE.clear(); S = build(vid); S_POST[0] = S['post']; nC = len(S['chunks'])
    qs = [q for q in Q if q['video'] == vid and q['b'] - q['a'] <= args.max_ev]
    def chunk_of(t): return min(int(t) // CH, nC - 1)
    events = {}
    for q in qs:
        ce = chunk_of(q['b'])
        for d in dists:
            c = nC - 1 if d == 'end' else ce + int(math.ceil(int(d) / CH))
            if c >= nC: continue
            events.setdefault(c, []).append((q, d))
    print(vid, 'dur %.0f' % S['dur'], 'chunks', nC, 'questions', len(qs), 'events', sum(len(v) for v in events.values()), flush=True)
    res = {(q['uid'], d): dict(uid=q['uid'], dist=d, answer=q['answer'], a=q['a'], b=q['b'], qtype=q['qtype']) for q in qs for d in dists}
    sids = {q['uid']: suffix_ids(q['question']) for q in qs}
    def maxpos_upto(k): return int(S['pos'][:, :, :S['spans'][k][1]].max())
    # stream full-history and recent-window caches together
    cA, _ = fwd(S, 0, S['P'], None); cB = copy.deepcopy(cA); kept = []
    for k in range(nC):
        a, b = S['spans'][k]
        cA, _ = fwd(S, a, b, cA, [k]); cB, _ = fwd(S, a, b, cB, [k]); kept.append((k, b - a))
        if len(kept) > K:
            cur = kept; kept = kept[-K:]; idx = torch.cat(evict(cur, {kk for kk, _ in kept}, S['P']))
            for li in FULL:
                L = cB.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]
            assert cB.get_seq_length() == S['P'] + sum(n for _, n in kept), (cB.get_seq_length(), S['P'], kept)
        for q, d in events.get(k, []):
            mp = maxpos_upto(k); r = res[(q['uid'], d)]; r.update(ask_chunk=k, ask_time=S['spans'] and S['chunks'][k][-1], evidence_chunk=chunk_of(q['b']),
                                                                 evidence_in_window=(k - chunk_of(q['b'])) < K, kv_tokens_A=cA.get_seq_length(), kv_tokens_B=cB.get_seq_length())
            r['full_history'] = answer(copy.deepcopy(cA), mp, sids[q['uid']]).tolist()
            r['recent_kv'] = answer(copy.deepcopy(cB), mp, sids[q['uid']]).tolist()
            # recent window only: fresh state, same KV chunks and positions
            cC, _ = fwd(S, 0, S['P'], None)
            for kk, _n in kept: cC, _ = fwd(S, S['spans'][kk][0], S['spans'][kk][1], cC, [kk])
            r['recent_only'] = answer(cC, mp, sids[q['uid']]).tolist(); del cC
    for q in qs:
        ev = sorted({chunk_of(t) for t in range(int(q['a']), int(q['b']) + 1)})
        cD, _ = fwd(S, 0, S['P'], None)
        for kk in ev: cD, _ = fwd(S, S['spans'][kk][0], S['spans'][kk][1], cD, [kk])
        lpD = answer(cD, int(S['pos'][:, :, :S['spans'][ev[-1]][1]].max()), sids[q['uid']]).tolist(); del cD
        for d in dists: res[(q['uid'], d)]['evidence_only'] = lpD; res[(q['uid'], d)]['evidence_chunks'] = ev
    del cA, cB; torch.cuda.empty_cache()
    out = dict(video=vid, duration=S['dur'], n_chunks=nC, K=K, chunk_s=CH, step_s=ST, t=time.time() - t0, tokens_per_chunk=S['spans'][1][1] - S['spans'][1][0],
               max_mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1), results=[v for v in res.values() if 'full_history' in v or 'evidence_only' in v])
    json.dump(out, open(outp + '.tmp', 'w')); os.replace(outp + '.tmp', outp)
    L2I = {L: i for i, L in enumerate('ABCD')}
    for cond in ['full_history', 'recent_kv', 'recent_only', 'evidence_only']:
        for d in dists:
            rr = [v for v in out['results'] if v['dist'] == d and cond in v]
            if rr: print('  %-14s dist %-5s n %2d acc %.2f' % (cond, d, len(rr), np.mean([int(np.argmax(v[cond])) == L2I[v['answer']] for v in rr])), flush=True)
    print('done', vid, '%.0fs' % out['t'], 'mem', out['max_mem_GB'], flush=True)
print('ALL_DONE', flush=True)

