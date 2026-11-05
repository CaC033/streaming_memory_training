"""ovo-37 audio with a content control (Qwen3-Omni-30B-A3B-Instruct, thinker only, official HF forward, one question at a time).
Evidence clip [max(0, a-5), min(dur, b+5)] only; frames at 1 fps (at least 4, at most 32, uniform over the clip, even count), each frame resized to
multiples of 32 px with 64-128 visual tokens per frame pair; three conditions on identical frames and prompt:
  own   : the clip's own audio track (16 kHz mono, use_audio_in_video)
  other : an equal-length audio segment from another video that has audio (use_audio_in_video)
  none  : no audio
Prompt = video + '\\n' + question + options + "Answer with the option's letter ..." (as lvb_q3o_native); score = letter log-probs
(A / ' A' merged by logsumexp). Audio segments are pre-cut by rc37_prep_audio.py. One row per question to --out (resume by id)."""
import os, sys, json, math, time, argparse, numpy as np, torch
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
ap = argparse.ArgumentParser(); ap.add_argument('--plan', required=True); ap.add_argument('--audiodir', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--maxf', type=int, default=32); ap.add_argument('--maxtok', type=int, default=128)
args = ap.parse_args()
from memq3o import model, proc, LET, LETTERS, DEV
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu as dcpu
VR = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw'
Q = {}
for l in open('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/lvb_full_stream.jsonl'):
    x = json.loads(l); Q[x['id']] = x
F_ = 32
def smart_resize(h, w, factor, min_pixels, max_pixels):
    hb = max(factor, round(h / factor) * factor); wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels); hb = max(factor, math.floor(h / beta / factor) * factor); wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w)); hb = math.ceil(h * beta / factor) * factor; wb = math.ceil(w * beta / factor) * factor
    return hb, wb
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
plan = sorted(json.load(open(args.plan)), key=lambda p: (p['video'], p['id']))[args.part::args.nparts]
if args.limit: plan = plan[:args.limit]
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
fo = open(args.out, 'a')
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': '@@Q@@'}]}], tokenize=False, add_generation_prompt=True)
@torch.no_grad()
def run(text, arr, meta, sfps, aud):
    kw = dict(videos=[np.ascontiguousarray(arr)], video_metadata=[meta], do_sample_frames=False, fps=sfps, return_tensors='pt',
              size={'shortest_edge': 4096, 'longest_edge': 400_000_000})
    if aud is not None: kw.update(audio=[aud], use_audio_in_video=True)
    fi = dict(proc(text=[text], **kw)); fi = {k: (t.to(DEV) if hasattr(t, 'to') else t) for k, t in fi.items()}
    fi['pixel_values_videos'] = fi['pixel_values_videos'].to(torch.bfloat16)
    if 'input_features' in fi: fi['input_features'] = fi['input_features'].to(torch.bfloat16)
    g = model(**fi, use_audio_in_video=aud is not None, logits_to_keep=1).logits[0, -1].float()
    lg = torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS]).cpu()
    nat = int((fi['input_ids'] == model.config.audio_token_id).sum()); return lg, int(fi['input_ids'].shape[1]), nat
def one(p):
    x = Q[p['id']]; v = p['video']; t0 = time.time(); s0, s1 = p['s0'], p['s1']; L = s1 - s0
    vr = VideoReader(f'{VR}/{v}.mp4', ctx=dcpu(0)); fps = vr.get_avg_fps(); n = len(vr); h0, w0 = vr[0].shape[:2]; del vr
    nf = int(min(args.maxf, max(4, int(L))) // 2 * 2)
    idx = [min(n - 1, int(round((s0 + (i + 0.5) * L / nf) * fps))) for i in range(nf)]
    H_, W_ = smart_resize(h0, w0, F_, (args.maxtok // 2) * F_ * F_, args.maxtok * F_ * F_)
    vr = VideoReader(f'{VR}/{v}.mp4', ctx=dcpu(0), width=W_, height=H_); arr = vr.get_batch(idx).asnumpy(); del vr
    sfps = nf / L; meta = VideoMetadata(total_num_frames=nf, fps=sfps, frames_indices=list(range(nf)), duration=L, video_backend='decord')
    text = tmpl.replace('@@Q@@', '\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly.")
    A = {k: np.load(f"{args.audiodir}/{p['id']}_{k}.npy").astype(np.float32) / 32767.0 for k in ('own', 'other')}
    assert len(A['own']) == len(A['other']) == int(round(L * 16000)), (len(A['own']), len(A['other']), L)
    r = dict(id=p['id'], grp=p['grp'], video=v, task=x['task'], gt=x['gt'], clip=[s0, s1], frames=nf, wh=[W_, H_], donor=p['donor'], res={}, ntok={}, natok={})
    for nm, aud in [('none', None), ('own', A['own']), ('other', A['other'])]:
        lg, nt, na = run(text, arr, meta, sfps, aud)
        r['res'][nm] = [round(float(t), 4) for t in lg[:len(x['options'])]]; r['ntok'][nm] = nt; r['natok'][nm] = na
    r['sec'] = round(time.time() - t0, 1); return r, x, nf, W_, H_, L
for p in plan:
    if p['id'] in done: continue
    try: r, x, nf, W_, H_, L = one(p)
    except Exception as e:
        print('ERROR', p['id'], repr(e)[:300], flush=True); fo.write(json.dumps(dict(id=p['id'], grp=p['grp'], error=repr(e)[:300])) + '\n'); fo.flush(); torch.cuda.empty_cache(); continue
    fo.write(json.dumps(r) + '\n'); fo.flush()
    print(p['id'], p['grp'], 'clip %.0fs' % L, 'frames', nf, (W_, H_), 'tok', r['ntok'], r['sec'], 's', {k: int(np.argmax(s) == x['gt']) for k, s in r['res'].items()},
          'mem %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print('ALL_DONE', flush=True)
