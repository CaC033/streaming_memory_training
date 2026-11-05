"""Caption check on LVBench evidence spans (offline diagnostic; uses the annotated evidence times, not a streaming method).
Q1 How much answer information do the self-captions keep? Q2 Does cutting an event into fixed 16 s chunks hurt the captions?
For each question, the evidence span [a, b] (1 fps, 320x240, at most 64 frames, evenly subsampled if longer) is used for:
  evidence clip as video -> answer                     (visual reference)
  per-chunk captions of the chunks overlapping [a, b] (results/lvb_cap, each chunk captioned alone) as text -> answer
  one caption of the union of the covered chunks (same frames as the chunk captions, not cut), '2n-3n sentences', limit 80 x n -> answer
  one caption of the evidence span only (cropped), '2n-3n sentences', limit 80 x n -> answer
  one caption of the evidence span only, original '2-3 sentences', limit 80 -> answer
  question only (no video, no captions) -> answer
Pre-registered (Q2, cutting): union caption - per-chunk captions >= +0.02 with CI > 0 on questions whose evidence covers > 1 chunk. Span - union = effect of cropping to the oracle span (diagnostic)."""
import os, json, time, argparse, math, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; CH = 16; MAXF = 256; MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice'
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; Q = sorted(Q, key=lambda x: (x['video'], str(x['uid'])))[args.part::args.nparts]
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        try: done.add(json.loads(l)['uid'])
        except Exception: pass
for x in Q: assert os.path.exists(f"{MS}/results/lvb_cap/{x['video']}.json"), x['video']
fo = open(args.out, 'a')
SUFFIX = "\nAnswer with the option's letter from the given choices directly."
LETID = {L: sorted({proc.tokenizer.encode(s, add_special_tokens=False)[0] for s in [L, ' ' + L]}) for L in 'ABCD'}
def prompt(content): return proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def run(text, frames=None, gen=0, secs=None):
    if frames is None: inp = proc(text=[text], return_tensors='pt')
    else:
        rel = [s_ - secs[0] for s_ in secs]
        meta = [VideoMetadata(total_num_frames=rel[-1] + 1, fps=1.0, frames_indices=rel, duration=float(rel[-1] + 1), video_backend='decord')]
        inp = proc(text=[text], videos=[np.ascontiguousarray(frames)], video_metadata=meta, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = {k: (v.to('cuda') if hasattr(v, 'to') else v) for k, v in dict(inp).items()}
    if 'pixel_values_videos' in inp: inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    with torch.no_grad():
        if gen:
            out = model.generate(**inp, max_new_tokens=gen, do_sample=False); ng = out.shape[1] - inp['input_ids'].shape[1]
            return proc.tokenizer.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True).strip(), int(ng), bool(ng >= gen)
        lg = model(**inp).logits[0, -1].float()
    return torch.stack([torch.logsumexp(lg[LETID[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().round(4).tolist()
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
VR = {}
for x in Q:
    if x['uid'] in done: continue
    t0 = time.time(); v = x['video']; a, b = sorted([float(x['a']), float(x['b'])])
    if v not in VR: VR.clear(); VR[v] = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240)
    vr = VR[v]; fps = vr.get_avg_fps(); n = len(vr)
    nsec = int((n - 1) / fps - 0.5) + 1                 # seconds with a valid frame index
    def sec_list(s0, s1):
        L_ = [s_ for s_ in range(int(s0), max(int(s1), int(s0) + 2)) if s_ < nsec]
        if len(L_) < 2: L_ = [nsec - 2, nsec - 1]
        if len(L_) % 2: L_ = L_ + [L_[-1] + 1] if L_[-1] + 1 < nsec else [L_[0] - 1] + L_
        if len(L_) > MAXF: L_ = [L_[int(i)] for i in np.linspace(0, len(L_) - 1, MAXF)]; L_ = L_[:len(L_) - len(L_) % 2]
        return L_
    grab = lambda S_: vr.get_batch([min(n - 1, int(round((s_ + 0.5) * fps))) for s_ in S_]).asnumpy()
    secs = sec_list(math.floor(a), math.ceil(b)); frames = grab(secs)
    C = json.load(open(f"{MS}/results/lvb_cap/{v}.json")); ev = [k for k, (s, e) in enumerate(C['chunk_times']) if e > a and s < b] or [min(range(len(C['chunk_times'])), key=lambda k: abs(C['chunk_times'][k][0] - a))]
    usecs = sec_list(C['chunk_times'][ev[0]][0], C['chunk_times'][ev[-1]][1]); uframes = grab(usecs)
    q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=a, b=b, n_chunks=len(ev), span_secs=[secs[0], secs[-1]], union_secs=[usecs[0], usecs[-1]], n_frames=len(frames), n_frames_union=len(uframes), qtype=x.get('qtype'), res={}, text={}, gen={})
    r['res']['evidence clip as video'] = run(prompt([{'type': 'video'}, {'type': 'text', 'text': q + SUFFIX}]), frames, secs=secs)
    chunk_notes = '\n'.join(f"From {mmss(C['chunk_times'][k][0])} to {mmss(C['chunk_times'][k][1])}: {C['captions'][k].strip()}" for k in ev)
    r['res']['per-chunk captions'] = run(prompt([{'type': 'text', 'text': 'Notes about the relevant part of a video:\n' + chunk_notes + '\n' + q + SUFFIX}]))
    nch = len(ev); sent = '2-3' if nch == 1 else f'{2 * nch}-{3 * nch}'
    def P(dur, sn): return (f'Describe this {dur}-second clip from a longer video in {sn} sentences. Mention the people, objects, actions, the setting, and any visible text or numbers. Be factual and specific.')
    conds = [('union caption (covered chunks, not cut)', usecs, uframes, sent, min(80 * nch, 640)), ('span caption (evidence only), same budget', secs, frames, sent, min(80 * nch, 640)), ('span caption (evidence only), 80 tokens', secs, frames, '2-3', 80)]
    for nm, S_, Fr, sn, lim in conds:
        if nm.endswith('80 tokens') and nch == 1: r['text'][nm] = r['text']['span caption (evidence only), same budget']; r['gen'][nm] = r['gen']['span caption (evidence only), same budget']; r['res'][nm] = r['res']['span caption (evidence only), same budget']; continue
        cap, ng, hit = run(prompt([{'type': 'video'}, {'type': 'text', 'text': P(S_[-1] - S_[0] + 1, sn)}]), Fr, gen=lim, secs=S_); r['text'][nm] = cap; r['gen'][nm] = [ng, hit]
        r['res'][nm] = run(prompt([{'type': 'text', 'text': f'Notes about the relevant part of a video:\nFrom {mmss(S_[0])} to {mmss(S_[-1] + 1)}: {cap}\n' + q + SUFFIX}]))
    r['res']['question only'] = run(prompt([{'type': 'text', 'text': q + SUFFIX}]))
    r['tokens'] = dict(per_chunk=sum(len(proc.tokenizer.encode(C['captions'][k].strip())) for k in ev), **{k: len(proc.tokenizer.encode(t)) for k, t in r['text'].items()}); r['sec'] = round(time.time() - t0, 1)
    fo.write(json.dumps(dict(r, kind='q')) + '\n'); fo.flush()
print('ALL_DONE', flush=True)

