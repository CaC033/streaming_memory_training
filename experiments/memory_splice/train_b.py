import os, sys, json, time, math, random, argparse
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
from peft import LoraConfig, get_peft_model
ap = argparse.ArgumentParser()
ap.add_argument('--samples'); ap.add_argument('--videos'); ap.add_argument('--model'); ap.add_argument('--out')
ap.add_argument('--window', type=int, default=4096); ap.add_argument('--chunk', type=int, default=16)
ap.add_argument('--rank', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--n_train', type=int, default=1200); ap.add_argument('--budget_min', type=float, default=12); ap.add_argument('--save_every', type=int, default=40)
ap.add_argument('--black_evidence', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--max_post', type=int, default=10000); ap.add_argument('--workers', type=int, default=6)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); T0 = time.time()
torch.manual_seed(0)
proc = AutoProcessor.from_pretrained(args.model)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda')
base = model; lm = base.model.language_model; DEV = 'cuda'
LETTERS = 'ABCDE'
LET = [sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS]
VTOK = base.config.video_token_id
# sliding window on full-attention layers (bounded KV)
ATT = type(lm.layers[[i for i, t in enumerate(base.config.text_config.layer_types) if t == 'full_attention'][0]].self_attn)
_af = ATT.forward; SW = {'w': args.window}
def att_fwd(self, *a, **k):
    if SW['w']: k['sliding_window'] = SW['w']
    return _af(self, *a, **k)
ATT.forward = att_fwd
for p in base.parameters(): p.requires_grad_(False)
cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=r'.*linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)')
model = get_peft_model(base, cfg)
extra = []
for n, m in lm.named_modules():
    if n.endswith('linear_attn'):
        for pn in ['A_log', 'dt_bias']:
            p = getattr(m, pn); p.data = p.data.float(); p.requires_grad_(True); extra.append((f'{n}.{pn}', p))
params = [p for p in model.parameters() if p.requires_grad]
print('trainable', sum(p.numel() for p in params), 'extra tensors', len(extra), flush=True)
lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); lm.config.use_cache = False
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
CK = os.path.join(args.out, 'ckpt.pt'); step = 0; hist = []
if os.path.exists(CK):
    st = torch.load(CK, map_location='cpu', weights_only=False)
    model.load_state_dict(st['model'], strict=False); opt.load_state_dict(st['opt']); step = st['step']; hist = st['hist']
    print('resumed at sample', step, flush=True)
def save():
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if 'lora_' in k or k.endswith('A_log') or k.endswith('dt_bias')}
    torch.save(dict(model=sd, opt=opt.state_dict(), step=step, hist=hist), CK + '.tmp'); os.replace(CK + '.tmp', CK)
def decode(s):
    frames, ev = [], None; n0 = 0
    for seg in s['segments']:
        vr = VideoReader(f"{args.videos}/{seg['video']}.mp4", ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round(x * fps))) for x in np.arange(seg['start'] + 0.5, seg['end'], 1.0)]
        if not idx: continue
        arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
        arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        if seg['role'] == 'evidence':
            ev = (n0, n0 + len(idx))
            if args.black_evidence: arr = np.zeros_like(arr)
        frames.append(arr); n0 += len(idx)
    return np.concatenate(frames, 0), ev
def build(s):
    arr, ev = decode(s); T = len(arr)
    chunks = [list(range(c, min(c + args.chunk, T))) for c in range(0, T, args.chunk)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + \
              [{'type': 'text', 'text': '\n' + s['question'] + "\nAnswer with the option's letter from the given choices directly."}]
    txt = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    vids = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[txt], videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    return inp, ev
def run(inp):
    ids = inp['input_ids'].to(DEV)
    pos, _ = base.model.get_rope_index(ids, inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    with torch.no_grad():
        vo = base.model.get_video_features(inp['pixel_values_videos'].to(DEV), inp['video_grid_thw'].to(DEV), return_dict=True)
        vis = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    e = base.get_input_embeddings()(ids).clone(); e[ids == VTOK] = vis
    h = lm(inputs_embeds=e, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
    lg = base.lm_head(h)[0].float()
    return torch.stack([torch.logsumexp(lg[l], 0) for l in LET]), ids.shape[1]
S = [s for s in json.load(open(args.samples)) if s.get('post', 0) <= args.max_post]
random.Random(0).shuffle(S); S = S[:args.n_train]
if args.check:
    SW['w'] = 0; inp, _ = build(S[0]); model.eval()
    with torch.no_grad(): a, n = run(inp)
    SW['w'] = 10 ** 7
    with torch.no_grad(): b, _ = run(inp)
    print('tokens', n, 'no-window vs huge-window max diff', float((a - b).abs().max()), flush=True); SW['w'] = args.window
class DS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        inp, ev = build(self.items[i]); return dict(inp), ev, self.items[i]
DL = torch.utils.data.DataLoader(DS(S[step:]), batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=2, persistent_workers=False)
model.train(); opt.zero_grad(set_to_none=True)
t1 = time.time()
for inp, ev, s in DL:
    sc, n = run(inp)
    loss = F.cross_entropy(sc[None], torch.tensor([LETTERS.index(s['answer'])], device=DEV))
    (loss / args.accum).backward(); step += 1
    if step % args.accum == 0:
        lr = args.lr * min(1.0, step / (args.accum * 10)); [g.__setitem__('lr', lr) for g in opt.param_groups]
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    hist.append(dict(step=step, loss=float(loss.detach()), correct=int(int(sc.argmax()) == LETTERS.index(s['answer'])), tokens=n, sec=round(time.time() - t1, 1))); t1 = time.time()
    if step % 10 == 0:
        h = hist[-50:]; print('sample', step, 'loss %.3f acc %.2f tok %d sec/sample %.1f mem %.1fGB' % (np.mean([x['loss'] for x in h]), np.mean([x['correct'] for x in h]), n, np.mean([x['sec'] for x in h[-10:]]), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if step % args.save_every == 0 or (time.time() - T0) / 60 > args.budget_min:
        save()
        if (time.time() - T0) / 60 > args.budget_min: print('budget reached, saved at', step, flush=True); sys.exit(0)
save(); open(os.path.join(args.out, 'DONE'), 'w').write(str(step)); print('TRAIN_DONE', step, flush=True)

