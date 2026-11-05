import os, sys, json, glob, time, copy, argparse, re, hashlib
import numpy as np, torch, torch.nn.functional as F, cv2, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
ap = argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--block', type=int, default=30); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--check', action='store_true'); args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
RECIPE = {'cereals': 'cereal', 'coffee': 'coffee', 'friedegg': 'a fried egg', 'juice': 'orange juice', 'milk': 'chocolate milk', 'pancake': 'pancakes',
          'salat': 'a fruit salad', 'sandwich': 'a sandwich', 'scrambledegg': 'scrambled eggs', 'tea': 'tea'}
meta = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob('data/breakfast/data/*.parquet'))]).drop_duplicates('video_path')
meta = meta[(meta.camera == 'cam01') & meta.video_path.apply(lambda p: os.path.exists('data/breakfast/' + p))].reset_index(drop=True)
meta['recipe'] = meta.video.str.split('_').str[-1]
def steps(labels):
    s = []
    for l in labels:
        if l['label'] == 'SIL': continue
        a = l['label'].replace('_', ' ')
        if s and s[-1][0] == a: s[-1] = (a, s[-1][1], l['end'])
        else: s.append((a, l['start'], l['end']))
    return s
meta['steps'] = meta.labels.apply(steps)
rng = np.random.default_rng(0)
pairs = []
for i, a in meta.iterrows():
    if len(a.steps) < 3: continue
    same = meta[(meta.participant == a.participant) & (meta.recipe != a.recipe)]
    diff = meta[(meta.participant != a.participant) & (meta.recipe != a.recipe)]
    for kind, pool in [('same_person', same), ('different_person', diff)]:
        if len(pool): pairs.append((kind, i, int(pool.index[rng.integers(len(pool))])))
vocab = sorted({x[0] for s in meta.steps for x in s})
def make_questions(A, B, seed):
    r = np.random.default_rng(seed); sa = [x[0] for x in A.steps]; sb = [x[0] for x in B.steps]; rec = RECIPE[A.recipe]; qs = []
    def mcq(correct, prefer):
        opts = [correct]
        for c_ in prefer + list(r.permutation([v for v in vocab if v not in prefer])):
            if c_ not in opts and len(opts) < 4: opts.append(c_)
        perm = r.permutation(4); opts = [opts[j] for j in perm]; return opts, 'ABCD'[opts.index(correct)]
    k = int(r.integers(len(sa) - 1))
    prefer = [x for x in sb if x != sa[k + 1]][:1] + [x for x in sa if x not in (sa[k], sa[k + 1])][:2]
    opts, ans = mcq(sa[k + 1], prefer); qs.append(dict(kind='next_step', text=f"In the part of the video where someone is making {rec}, which step came immediately after '{sa[k]}'?", options=opts, answer=ans))
    opts, ans = mcq(sa[0], [x for x in sb if x != sa[0]][:1] + [x for x in sa[1:] if x != sa[0]][:2]); qs.append(dict(kind='first_step', text=f"In the part of the video where someone is making {rec}, what was the first step?", options=opts, answer=ans))
    opts, ans = mcq(sa[-1], [x for x in sb if x != sa[-1]][:1] + [x for x in sa[:-1] if x != sa[-1]][:2]); qs.append(dict(kind='last_step', text=f"In the part of the video where someone is making {rec}, what was the last step?", options=opts, answer=ans))
    qs.append(dict(kind='count_steps', text=f"In the part of the video where someone is making {rec}, how many steps were performed in total? Answer with a single integer.", answer=str(len(sa))))
    return qs
pairs = pairs[args.shard::args.nshards]
if args.limit: pairs = pairs[:args.limit]
print('pairs in shard', len(pairs), 'vocab', len(vocab), flush=True)

proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
lm = model.model.language_model; DEV = 'cuda'
LT = model.config.text_config.layer_types; LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
VTOK = model.config.video_token_id
EOS = {proc.tokenizer.eos_token_id, proc.tokenizer.convert_tokens_to_ids('<|im_end|>'), proc.tokenizer.convert_tokens_to_ids('<|endoftext|>')}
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

FR = {}
def frames_1fps(path):
    if path in FR: return FR[path]
    cap = cv2.VideoCapture('data/breakfast/' + path); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(round((t + 0.5) * fps)): t for t in range(int(n / fps))}; out = {}; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i in want: out[want[i]] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    FR.clear(); FR[path] = [out[t] for t in sorted(out)]; return FR[path]
def compose(fa, fb, cond, block):
    if cond == 'A_alone': seq = list(fa)
    elif cond == 'A_then_B': seq = list(fa) + list(fb)
    elif cond == 'B_then_A': seq = list(fb) + list(fa)
    else:
        seq = []; ia = ib = 0
        while ia < len(fa) or ib < len(fb):
            seq += fa[ia:ia + block]; ia += block; seq += fb[ib:ib + block]; ib += block
    if len(seq) % 2: seq = seq[:-1]
    return seq
@torch.no_grad()
def prefill(seq):
    content = [{'type': 'text', 'text': 'Below is a video.'}, {'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); n = len(seq)
    vm = VideoMetadata(total_num_frames=n, fps=1.0, frames_indices=list(range(n)), duration=float(n), video_backend='opencv')
    inp = proc(text=[pre], videos=[np.stack(seq)], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to(DEV)
    pos, _ = model.model.get_rope_index(inp['input_ids'], inp['mm_token_type_ids'], None, inp['video_grid_thw'], attention_mask=inp['attention_mask'])
    emb = model.get_input_embeddings()(inp['input_ids']); vo = model.model.get_video_features(inp['pixel_values_videos'], inp['video_grid_thw'], return_dict=True)
    emb[inp['input_ids'] == VTOK] = torch.cat(list(vo.pooler_output), 0).to(emb.dtype)
    out = lm(inputs_embeds=emb, position_ids=pos, use_cache=True)
    return out.past_key_values, int(pos.max()), post, int(inp['input_ids'].shape[1])
@torch.no_grad()
def ask(cache, maxpos, post, text, mcq=True, max_new=6):
    sid = torch.tensor(proc.tokenizer.encode('\n' + text + post, add_special_tokens=False), device=DEV)
    e = model.get_input_embeddings()(sid[None]); p = (maxpos + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    c2 = copy.deepcopy(cache); out = lm(inputs_embeds=e, position_ids=p, past_key_values=c2, use_cache=True); h = out.last_hidden_state[:, -1]
    lg = model.lm_head(h)[0].float()
    if mcq: return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().tolist()
    toks = []; cur = maxpos + len(sid); c2 = out.past_key_values
    for _ in range(max_new):
        nt = int(lg.argmax())
        if nt in EOS: break
        toks.append(nt); cur += 1
        o2 = lm(inputs_embeds=model.get_input_embeddings()(torch.tensor([[nt]], device=DEV)), position_ids=torch.full((3, 1, 1), cur, device=DEV), past_key_values=c2, use_cache=True)
        c2 = o2.past_key_values; lg = model.lm_head(o2.last_hidden_state[:, -1])[0].float()
    return re.sub(r'</?think>', '', proc.tokenizer.decode(toks, skip_special_tokens=True)).strip()
CONDS = ['A_alone', 'A_then_B', 'B_then_A', 'interleaved']
t0 = time.time()
for kind, ia, ib in pairs:
    A, B = meta.loc[ia], meta.loc[ib]; pid = f'{kind}__{A.video}__{B.video}'; outp = os.path.join(args.out, pid + '.json')
    if os.path.exists(outp): continue
    seed = int(hashlib.md5(pid.encode()).hexdigest()[:8], 16); qs = make_questions(A, B, seed)
    fb = frames_1fps(B.video_path); fb = list(fb); fa = list(frames_1fps(A.video_path))
    rec = dict(pair=pid, kind=kind, A=A.video, B=B.video, recipe_A=A.recipe, recipe_B=B.recipe, steps_A=[x[0] for x in A.steps], steps_B=[x[0] for x in B.steps],
               len_A_s=len(fa), len_B_s=len(fb), questions=qs, results={})
    for cond in CONDS:
        seq = compose(fa, fb, cond, args.block); cache, mp, post, ntok = prefill(seq); res = {'n_frames': len(seq), 'n_tokens': ntok}
        for j, q in enumerate(qs):
            if q['kind'] == 'count_steps': res[q['kind']] = ask(cache, mp, post, q['text'], mcq=False)
            else:
                txt = q['text'] + '\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCD', q['options'])) + "\nAnswer with the option's letter from the given choices directly."
                res[q['kind']] = ask(cache, mp, post, txt)
        rec['results'][cond] = res; del cache; torch.cuda.empty_cache()
    json.dump(rec, open(outp + '.tmp', 'w')); os.replace(outp + '.tmp', outp)
    L2I = {L: i for i, L in enumerate('ABCD')}
    summ = {cnd: ''.join('1' if int(np.argmax(rec['results'][cnd][q['kind']])) == L2I[q['answer']] else '0' for q in qs if q['kind'] != 'count_steps') + '|' + str(rec['results'][cnd]['count_steps']) for cnd in CONDS}
    print('done', pid, 'gt count', qs[-1]['answer'], summ, 'frames A/B', len(fa), len(fb), '%.0fs' % (time.time() - t0), flush=True)
    if args.check: break
print('ALL_DONE', flush=True)
