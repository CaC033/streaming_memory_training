"""ovo-36 question-aware descriptions (LVBench, Qwen3.5-9B). For each planned question (plan36.json):
  evidence slices = the 16 s high-res caption slices of lvb_cap_hr that overlap the annotated evidence span (same rule as lvb_captext 'evidence').
  (b) qaware       : each evidence slice re-described from the SAME hi-res frames as lvb_cap_hr (same wh, same 1 fps frame indices, same
                     greedy decoding, <= 80 new tokens), but the prompt contains the question (no options).
  (c) qaware_other : same prompt (this question), frames from an equal number of consecutive slices of another video (content control).
  (a) cap          : the existing question-agnostic lvb_cap_hr captions of the evidence slices.
  (d) q_only       : question + options only.
Text-only answering exactly as lvb_captext.py (header, 'From mm:ss to mm:ss: ...' lines with the OWN evidence slice times for a/b/c,
letter log-prob scoring with A / ' A' merged by logsumexp). Output one row per question to --out (resume by id).
--replicate N / --regen_grp D2: for the first N questions of this part / for questions of these groups also re-generate the question-agnostic
caption (original prompt, same frames) in this pipeline, store it as rep_a and score it as (a') 'cap_regen' (same-pipeline baseline)."""
import os, json, time, argparse, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--plan', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--replicate', type=int, default=0); ap.add_argument('--regen_grp', default='')
args = ap.parse_args()
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
B0 = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
VR = f'{B0}/lvu_oracle_ecbench/data/videos_raw'; CAPHR = f'{B0}/memory_splice/results/lvb_cap_hr'
proc = AutoProcessor.from_pretrained(MODEL); proc.tokenizer.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
LETTERS = 'ABCDE'; DEV = 'cuda'
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}
PROMPT0 = ('Describe this 16-second clip from a longer video in 2-3 sentences. Mention the people, objects, actions, the setting, '
           'and any visible text or numbers. Be factual and specific.')
def qprompt(q):
    return ('This 16-second clip comes from a longer video. Later someone will ask this question about the video: "' + q.strip() + '"\n'
            'Describe in 2-3 sentences what this clip shows that is needed to answer the question: the relevant people, objects, actions, '
            'how many there are and in what order, and any visible text or numbers. Be factual and specific.')
Q = {}
for l in open(f'{B0}/ovo_bench/data/lvb_full_stream.jsonl'):
    x = json.loads(l); Q[x['id']] = x
plan = json.load(open(args.plan))[args.part::args.nparts]
if args.limit: plan = plan[:args.limit]
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
fo = open(args.out, 'a'); CC = {}
def caps(v):
    if v not in CC: CC[v] = json.load(open(f'{CAPHR}/{v}.json'))
    return CC[v]
def frames(v, spans):
    C = caps(v); W_, H_ = C['wh']
    vr = VideoReader(f'{VR}/{v}.mp4', ctx=cpu(0), width=W_, height=H_); fps = vr.get_avg_fps(); n = len(vr)
    out = []
    for (a, b) in spans:
        idx = [min(n - 1, int(round((k + 0.5) * fps))) for k in range(a, b)]
        out.append(vr.get_batch(idx).asnumpy())
    del vr; return out
def gen(frames_list, prompt):
    txt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    res = [None] * len(frames_list)
    for L in sorted({len(f) for f in frames_list}):   # equal frame count and equal prompt in a batch -> no padding
        ids = [i for i, f in enumerate(frames_list) if len(f) == L]
        for j in range(0, len(ids), 4):
            b = ids[j:j + 4]; fl = [frames_list[i] for i in b]
            metas = [VideoMetadata(total_num_frames=len(f), fps=1.0, frames_indices=list(range(len(f))), duration=float(len(f)), video_backend='decord') for f in fl]
            inp = proc(text=[txt] * len(fl), videos=[np.ascontiguousarray(f) for f in fl], video_metadata=metas, do_sample_frames=False,
                       size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt', padding=True)
            inp = {k: (v.to(DEV) if hasattr(v, 'to') else v) for k, v in dict(inp).items()}; inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
            with torch.no_grad(): out = model.generate(**inp, max_new_tokens=80, do_sample=False)
            for i, o in zip(b, out): res[i] = proc.tokenizer.decode(o[inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    return res
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
HEAD = 'Notes written while watching earlier parts of the video:\n'
@torch.no_grad()
def score(notes, x):
    msg = [{'role': 'user', 'content': [{'type': 'text', 'text': notes + qtext(x) + "\nAnswer with the option's letter from the given choices directly."}]}]
    t = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = proc.tokenizer(t, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV)
    g = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
    return [round(float(v), 4) for v in torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu()], ids.shape[1]
def one(k, p):
    x = Q[p['id']]; v = x['video_rel']; C = caps(v); t0 = time.time()
    ct = [tuple(t) for t in C['chunk_times']]; T = [t for t in ct if t[1] <= x['realtime'] + 1e-6]
    ea, eb = sorted([float(x['ev_a']), float(x['ev_b'])])
    ev = [j for j, (a, b) in enumerate(T) if b > ea and a < eb] or [min(range(len(T)), key=lambda j: abs(T[j][0] - ea))]
    assert len(ev) == p['nch'], (p, ev)
    own_spans = [T[j] for j in ev]; cap_a = [C['captions'][j] for j in ev]
    Dct = [tuple(t) for t in caps(p['donor'])['chunk_times']]; don_spans = Dct[p['donor_start']:p['donor_start'] + len(ev)]
    assert len(don_spans) == len(ev)
    fo_own = frames(v, own_spans); fo_don = frames(p['donor'], don_spans); t1 = time.time()
    qp = qprompt(x['question']); desc_b = gen(fo_own, qp); desc_c = gen(fo_don, qp); t2 = time.time()
    r = dict(id=p['id'], grp=p['grp'], video=v, task=x['task'], gt=x['gt'], ev_spans=own_spans, donor=p['donor'], donor_spans=don_spans,
             cap_a=cap_a, desc_b=desc_b, desc_c=desc_c, res={}, ntok={})
    if k < args.replicate or p['grp'] in args.regen_grp.split(','): r['rep_a'] = gen(fo_own, PROMPT0)
    lines = lambda texts: HEAD + '\n'.join(f'From {mmss(a)} to {mmss(b)}: {c_.strip()}' for (a, b), c_ in zip(own_spans, texts)) + '\n'
    conds = [('q_only', ''), ('cap', lines(cap_a)), ('qaware', lines(desc_b)), ('qaware_other', lines(desc_c))] + ([('cap_regen', lines(r['rep_a']))] if 'rep_a' in r else [])
    for nm, notes in conds:
        r['res'][nm], r['ntok'][nm] = score(notes, x)
    r['sec'] = dict(decode=round(t1 - t0, 1), gen=round(t2 - t1, 1), total=round(time.time() - t0, 1)); return r, x, ev
for k, p in enumerate(plan):
    if p['id'] in done: continue
    try: r, x, ev = one(k, p)
    except Exception as e:
        print('ERROR', p['id'], repr(e)[:300], flush=True); fo.write(json.dumps(dict(id=p['id'], grp=p['grp'], error=repr(e)[:300])) + '\n'); fo.flush(); torch.cuda.empty_cache(); continue
    fo.write(json.dumps(r) + '\n'); fo.flush()
    print(k, p['id'], p['grp'], len(ev), 'slices', r['sec'], {nm: int(np.argmax(s) == x['gt']) for nm, s in r['res'].items()}, flush=True)
print('ALL_DONE', flush=True)
