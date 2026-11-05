"""ovo-15: in-stream record written from a few transient high-res frames per event (then discarded).
Events: the ovo-14 event spans (results/lvb_ins/rec/<video>.json 'events', from the stream's own boundary rule, causal). For each event
[a, b) in time order, --moments sample moments at a + (i + 0.5)(b - a)/M, each a natural pair of frames 0.5 s apart (all inside the event, already seen; a streaming system keeps a bounded buffer of
raw frames of the open event, at most 60 s) are decoded at high resolution (700-768 visual tokens per frame pair, as lvb_cap_hr.py), and
the frozen model writes 2-3 sentences with the current record in the prompt (fresh context: frames + record + instruction; no access to
the visual stream's cache), greedy, <= --wmax tokens. The record then follows ovo-11's multi rule (B tokens; oldest run of 4 same-level
items, newest 4 protected, merged by a text-only call). Output results/<out>/<video>.json with 'multi' (record), events, timings.
"""
import os, sys, json, time, math, argparse, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--vidfile', default='data/lvb_ins20_videos.txt'); ap.add_argument('--evdir', default='results/lvb_ins/rec')
ap.add_argument('--out', default='results/lvb_kf/rec'); ap.add_argument('--moments', type=int, default=2, help='sample moments per event; each moment = 2 frames 0.5 s apart (one temporal patch)'); ap.add_argument('--wmax', type=int, default=120)
ap.add_argument('--B', type=int, default=2048); ap.add_argument('--lo', type=int, default=700); ap.add_argument('--hi', type=int, default=768)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); TOK = proc.tokenizer
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
EOS = sorted({TOK.convert_tokens_to_ids('<|im_end|>'), 248044} - {None})
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
def dims(w, h, lo, hi):   # same as lvb_cap_hr.py
    best = None
    for hh in range(1, 80):
        for ww in range(1, 80):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def line(a, b, t): return f'From {mmss(a)} to {mmss(b)}: {t.strip()}'
def ntok(s): return len(TOK.encode(s, add_special_tokens=False))
WP = ('Notes written while watching earlier parts of the video:\n{notes}\n\nThe frames above are from {a} to {b} of the video (the part just watched). '
      'Describe what happens in this part in 2-3 sentences. Mention the people, objects, actions, the setting, and any visible text or numbers. '
      'If a person or object from the notes appears again, say so. Be factual and specific.')
MERGE_P = ('Below are consecutive notes about a long video, in time order. Merge them into ONE note of at most 50 words that covers '
           'the whole span. Keep names, on-screen text, numbers and the order of events. Write only the merged note.\n\n')
@torch.no_grad()
def write(frames, a, b, notes):
    txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': WP.format(notes=notes, a=mmss(a), b=mmss(b))}]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    K = len(frames); meta = VideoMetadata(total_num_frames=K, fps=K / max(1e-6, b - a), frames_indices=list(range(K)), duration=float(b - a), video_backend='decord')
    inp = proc(text=[txt], videos=[np.ascontiguousarray(frames)], video_metadata=[meta], do_sample_frames=False,
               size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = {k: (v.to('cuda') if hasattr(v, 'to') else v) for k, v in dict(inp).items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    nvt = int((inp['input_ids'] == model.config.video_token_id).sum()); L = inp['input_ids'].shape[1]
    g = model.generate(**inp, max_new_tokens=args.wmax, do_sample=False, eos_token_id=EOS, pad_token_id=TOK.pad_token_id)[0, L:].tolist()
    cut = next((i for i, t in enumerate(g) if t in EOS), None)
    return TOK.decode(g, skip_special_tokens=True).strip(), L, nvt, (g[:cut] if cut is not None else g), cut is None
@torch.no_grad()
def merge(items):
    t = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': MERGE_P + '\n'.join(line(a, b, x) for (a, b, x, _) in items)}]}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = TOK(t, return_tensors='pt', add_special_tokens=False).input_ids.cuda()
    g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=100, do_sample=False, eos_token_id=EOS, pad_token_id=TOK.pad_token_id)
    return TOK.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
def orun(items, protect):
    lim = len(items) - protect
    for i in range(0, lim - 3):
        if all(items[j][3] == items[i][3] for j in range(i, i + 4)): return i
    return None
V = args.videos.split(',') if args.videos else [l.strip() for l in open(args.vidfile) if l.strip()]
mine = V if args.videos else V[args.part::args.nparts]
QT = {}
for _l in open('data/lvb_full_stream.jsonl'):
    _x = json.loads(_l); QT[_x['video_rel']] = min(QT.get(_x['video_rel'], 1e18), float(_x['realtime']))
for v in mine:
    fo = f'{args.out}/{v}.json'
    if os.path.exists(fo): continue
    R = json.load(open(f'{args.evdir}/{v}.json')); events = [(a, b) for a, b, _ in R['events']]
    zthr_ = R['zthr']
    vr0 = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0)); h0, w0 = vr0[0].shape[:2]; del vr0; W_, H_ = dims(w0, h0, args.lo, args.hi)
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    items = []; log = []; tw = tm = td = 0.0; ptok = gtok = vtok = hits = 0; nmerge = 0
    for a, b in events:
        assert b > a
        ts = []
        for i in range(args.moments):   # each moment is a natural frame pair (0.5 s apart), as the stream and lvb_cap_hr feed frames
            t1 = a + (i + 0.5) * (b - a) / args.moments; t1 = max(a, min(t1, min(b, QT[v]) - 0.5)); ts += [t1, t1 + 0.5]
        assert max(ts) < b + 1e-6 and max(ts) <= QT[v] + 1e-6, (v, a, b, max(ts), QT[v])
        t0 = time.time(); fr = vr.get_batch([min(n - 1, int(round(t * fps))) for t in ts]).asnumpy(); td += time.time() - t0
        notes = '\n'.join(line(x, y, t) for (x, y, t, _) in items) or '(none yet)'
        torch.cuda.synchronize(); t0 = time.time(); txt, L, nvt, gids, hit = write(fr, a, b, notes); torch.cuda.synchronize(); tw += time.time() - t0
        ptok += L; vtok += nvt; gtok += len(gids); hits += hit; log.append((a, b, txt))
        items.append((a, b, txt, 0))
        while ntok('\n'.join(line(x, y, t) for (x, y, t, _) in items)) > args.B:
            i = orun(items, 4)
            if i is None: i = orun(items, 0)
            if i is None: items.pop(0); continue
            grp = items[i:i + 4]; torch.cuda.synchronize(); t0 = time.time(); out = merge(grp); torch.cuda.synchronize(); tm += time.time() - t0; nmerge += 1
            items[i:i + 4] = [(grp[0][0], grp[-1][1], out, grp[0][3] + 1)]
    rec = dict(video=v, B=args.B, max_caps=0, capdir='keyframes_hr', moments=args.moments, evdir=args.evdir, zthr=zthr_, wh=[W_, H_], multi='\n'.join(line(x, y, t) for (x, y, t, _) in items),
               levels=[it[3] for it in items], events=log, n_events=len(log), n_merge=nmerge, write_s=round(tw, 1), merge_s=round(tm, 1), decode_s=round(td, 1),
               video_s=R['video_s'], prompt_tok=ptok, video_tok=vtok, gen_tok=gtok, hit_limit=hits, record_tok=ntok('\n'.join(line(x, y, t) for (x, y, t, _) in items)))
    json.dump(rec, open(fo + '.tmp', 'w')); os.replace(fo + '.tmp', fo)
    print(v, 'events', len(log), 'write %.3f merge %.3f GPU s per video s; video tok/event %.0f; gen tok/event %.0f; hits %d' % (tw / R['video_s'], tm / R['video_s'], vtok / max(1, len(log)), gtok / max(1, len(log)), hits), flush=True)
print('ALL_DONE', flush=True)

