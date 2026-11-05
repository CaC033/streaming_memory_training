"""Localisation step 0, part 2 (GPU): question-first yes/no relevance probe of each 16 s chunk's middle frame pair (2 frames, 320x240, ~80 tokens).
Same 974 questions as lvb_fact. Prompt: 'Question: q / The video below is two frames from one moment of a much longer video.' + clip +
'Question: q / Does this clip contain anything relevant to answering the question? Answer yes or no.'  Score = log p(yes) - log p(no).
All prompts of one question have identical length (no time labels), so batches need no padding."""
import os, json, glob, time, argparse, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--bs', type=int, default=24)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; CH = 16
U = {}
for f in glob.glob('results/lvb_fact/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': U[r['uid']] = r
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q:
    if x['uid'] in U: byv.setdefault(x['video'], []).append(x)
vids = args.videos.split(':') if args.videos else sorted(byv)
done = set(json.loads(l)['uid'] for l in open(args.out)) if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
tok = proc.tokenizer
YES = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ['yes', 'Yes', ' yes', ' Yes', 'YES']})
NO = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ['no', 'No', ' no', ' No', 'NO']})
def msgs(q):
    c = [{'type': 'text', 'text': f'Question: {q}\nThe video below is two frames from one moment of a much longer video.'}, {'type': 'video'},
         {'type': 'text', 'text': f'Question: {q}\nDoes this clip contain anything relevant to answering the question? Answer yes or no.'}]
    return proc.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
for v in vids:
    if v not in byv: continue
    t0 = time.time(); vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]; T = len(idx)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    kf = [c[len(c) // 2 - 1: len(c) // 2 + 1] if len(c) >= 4 else c[:2] for c in chunks]
    frames = vr.get_batch([idx[f] for k in kf for f in k]).asnumpy().reshape(len(kf), 2, 240, 320, 3)
    for x in byv[v]:
        if x['uid'] in done: continue
        txt = msgs(x['question']); sc = []
        with torch.no_grad():
            for i in range(0, len(kf), args.bs):
                ks = list(range(i, min(i + args.bs, len(kf))))
                metas = [VideoMetadata(total_num_frames=2, fps=1.0, frames_indices=[0, 1], duration=2.0, video_backend='decord') for k in ks]
                inp = proc(text=[txt] * len(ks), videos=[np.ascontiguousarray(frames[k]) for k in ks], video_metadata=metas, do_sample_frames=False,
                           size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt', padding=True)
                assert int(inp['attention_mask'].min()) == 1
                inp = {k_: (t.to(DEV) if hasattr(t, 'to') else t) for k_, t in dict(inp).items()}
                inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
                lg = model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                sc += (torch.logsumexp(lg[:, YES], 1) - torch.logsumexp(lg[:, NO], 1)).cpu().tolist()
        fo.write(json.dumps(dict(uid=x['uid'], video=v, a=x['a'], b=x['b'], chunk_times=[(c[0], c[-1] + 1) for c in chunks], score=[round(s, 3) for s in sc])) + '\n'); fo.flush()
    print(v, len(kf), 'chunks', len(byv[v]), 'q', round(time.time() - t0), 's', flush=True)
print('ALL_DONE', flush=True)
