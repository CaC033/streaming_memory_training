import os, sys, json, re, time, math, hashlib, argparse
import numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata

SEG = 30; FPS = 1.0
ap = argparse.ArgumentParser()
ap.add_argument('--qfile'); ap.add_argument('--qids', default=None)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--out'); ap.add_argument('--model'); ap.add_argument('--frames')
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
os.makedirs(os.path.join(args.out, 'raw'), exist_ok=True)
Q = [json.loads(l) for l in open(args.qfile)]
if args.qids: keep = set(json.load(open(args.qids))); Q = [q for q in Q if q['qid'] in keep]
Q = Q[args.shard::args.nshards]
if args.smoke: Q = [q for q in Q if os.path.exists(os.path.join(args.frames, q['video'] + '.npy'))][:1]
print('GPUs', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'n_questions', len(Q), flush=True)
try:
    import fla; print('fla', fla.__version__, flush=True)
except Exception as e: print('fla import failed', repr(e)[:200], flush=True)

proc = AutoProcessor.from_pretrained(args.model)
t0 = time.time()
attn = 'sdpa'
try:
    import flash_attn; attn = 'flash_attention_2'
except Exception as e: print('flash_attn unavailable', repr(e)[:150], flush=True)
try:
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=attn, device_map='auto').eval()
except Exception as e:
    print('load with', attn, 'failed:', repr(e)[:300], '-> sdpa', flush=True); attn = 'sdpa'
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=attn, device_map='auto').eval()
print('loaded', type(model).__name__, 'attn', attn, '%.0fs' % (time.time() - t0), flush=True)
print('device map summary', sorted({str(v) for v in getattr(model, 'hf_device_map', {}).values()}), flush=True)
DEV = model.get_input_embeddings().weight.device

def mmss(s): s = int(s); return f"{s//60:02d}:{s%60:02d}"
_fr = {}
def frames_of(video):
    if video not in _fr:
        _fr.clear(); _fr[video] = (np.load(os.path.join(args.frames, video + '.npy'), mmap_mode='r'), json.load(open(os.path.join(args.frames, video + '.json'))))
    return _fr[video]
def duration(video): return float(frames_of(video)[1]['duration'])
def frames_at(video, secs):
    arr = frames_of(video)[0]; return np.ascontiguousarray(arr[[int(s) for s in secs]])
def meta(secs, dur):
    return VideoMetadata(total_num_frames=int(dur), fps=FPS, frames_indices=[int(s) for s in secs], duration=dur, video_backend='torchcodec')

def build_segments(q, dur):
    nseg = int(math.ceil(dur / SEG)); E = set()
    for a, b in q['intervals']:
        for k in range(int(a) // SEG, int(max(b - 1, a)) // SEG + 1):
            if k < nseg: E.add(k)
    E = sorted(E)
    cand = [k for k in range(nseg) if all(abs(k - e) >= 2 for e in E)]
    rng = np.random.default_rng(int(hashlib.md5(q['qid'].encode()).hexdigest()[:8], 16))
    D = sorted(rng.choice(cand, size=min(len(E), len(cand)), replace=False).tolist()) if cand else []
    return E, D, sorted(E + D)
def seg_secs(k, dur): return [t + 0.5 for t in range(k * SEG, min((k + 1) * SEG, int(dur)))]

def chat(content):
    return proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def prep(content, vids=None, metas=None):
    kw = dict(text=[chat(content)], return_tensors='pt')
    if vids: kw.update(videos=vids, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000})
    return proc(**kw).to(DEV)
def clean(s): return re.sub(r'</?think>', '', s or '').strip()
@torch.no_grad()
def gen(inputs, max_new):
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    return clean(proc.tokenizer.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))
def first_int(s):
    m = re.search(r'-?\d+', s or ''); return m.group(0) if m else ''

def tok1(w):
    t = proc.tokenizer.encode(w, add_special_tokens=False); return t[0] if len(t) == 1 else None
YES = sorted({t for t in map(tok1, ['yes', 'Yes', ' yes', ' Yes', 'YES']) if t is not None})
NO = sorted({t for t in map(tok1, ['no', 'No', ' no', ' No', 'NO']) if t is not None})
print('YES ids', YES, 'NO ids', NO, flush=True)
MAXSEG = 32; C0D = 768

@torch.no_grad()
def yes_no_logodds(inputs):
    lg = model(**inputs, logits_to_keep=1).logits[0, -1].float()
    ly = torch.logsumexp(lg[YES], 0); ln = torch.logsumexp(lg[NO], 0)
    top = int(lg.argmax())
    return float(ly - ln), top in YES or top in NO

def layout_answer(qq, segs, segf, segm, rng_lab, qfirst=True):
    head_txt = (f"Question: {qq}\n" if qfirst else "") + "Below are short clips taken from a much longer video, in time order. Each clip is labelled with its time range; the rest of the video is not shown."
    content = [{'type': 'text', 'text': head_txt}]
    for i, k in enumerate(segs): content += [{'type': 'text', 'text': f"Clip {i+1} ({rng_lab(k)}):"}, {'type': 'video'}]
    content += [{'type': 'text', 'text': f"Question: {qq}\nAnswer with a single integer only."}]
    inp = prep(content, [segf[k] for k in segs], [segm[k] for k in segs]); L = int(inp['input_ids'].shape[1])
    o = gen(inp, 16); del inp; torch.cuda.empty_cache(); return o, L

def uniform_answer(qq, allfr, allsec, dur, n, qfirst=True):
    n = min(n, len(allsec)); idx = sorted(set(np.linspace(0, len(allsec) - 1, n).round().astype(int).tolist()))
    if len(idx) % 2: idx = idx[:-1] if len(idx) > 2 else idx
    fr = np.stack([allfr[i] for i in idx]); secs = [allsec[i] for i in idx]
    intro = (f"Question: {qq}\n" if qfirst else "") + "Below are frames uniformly sampled from the whole video."
    inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nAnswer with a single integer only."}], [fr], [meta(secs, dur)])
    L = int(inp['input_ids'].shape[1]); o = gen(inp, 16); del inp; torch.cuda.empty_cache(); return o, L, len(idx)

if True:
    ex = chat([{'type': 'text', 'text': 'hi'}]); print('template tail', repr(ex[-80:]), flush=True)

for q in Q:
    outp = os.path.join(args.out, 'raw', q['qid'] + '.json')
    if os.path.exists(outp): print('skip', q['qid'], flush=True); continue
    t0 = time.time(); rec = dict(qid=q['qid'], qtype=q['qtype'], gt=q['answer'], question=q['question'], video=q['video'], gpu=torch.cuda.get_device_name(0), attn=attn)
    dur = duration(q['video']); E, D, S = build_segments(q, dur); qq = q['question']
    nseg = int(math.ceil(dur / SEG)); allk = [k for k in range(nseg) if len(seg_secs(k, dur)) >= 2]
    if args.smoke: allk = sorted(set(allk[:3]) | set(E[:2]))
    rec.update(duration=dur, E=E, D=D, S_oracle=S, n_segments=len(allk))
    def rng_lab(k): return f"{mmss(k*SEG)}-{mmss(min((k+1)*SEG, dur))}"
    segf, segm, lo, okfmt = {}, {}, {}, 0
    for i, k in enumerate(allk):
        segf[k] = frames_at(q['video'], seg_secs(k, dur)); segm[k] = meta(seg_secs(k, dur), dur)
        intro = f"Question: {qq}\nThe video below is one 30-second clip ({rng_lab(k)}) taken from a much longer video."
        inp = prep([{'type': 'text', 'text': intro}, {'type': 'video'}, {'type': 'text', 'text': f"Question: {qq}\nDoes this clip contain anything relevant to answering the question? Answer yes or no."}], [segf[k]], [segm[k]])
        lo[k], ok = yes_no_logodds(inp); okfmt += ok; del inp
        if i == 0: print('first segment scored, %.1fs' % (time.time() - t0), flush=True)
    rec['t_score'] = time.time() - t0; rec['top_token_is_yes_or_no'] = okfmt / len(allk)
    rec['logodds'] = {str(k): v for k, v in lo.items()}
    pys = {k: 1 / (1 + math.exp(-v)) for k, v in lo.items()}
    rec['p_yes'] = {str(k): round(v, 4) for k, v in pys.items()}
    order = sorted(allk, key=lambda k: -lo[k])
    thr = [k for k in order if pys[k] > 0.5][:MAXSEG] or order[:1]
    top = order[:min(2 * len(E), MAXSEG)]
    rec['N_thr_segs'] = sorted(thr); rec['N_top_segs'] = sorted(top); rec['n_pos_over_0.5'] = sum(1 for k in allk if pys[k] > 0.5)
    o, L = layout_answer(qq, sorted(thr), segf, segm, rng_lab); rec.update(N_thr_out=o, N_thr=first_int(o), N_thr_len=L)
    o, L = layout_answer(qq, sorted(top), segf, segm, rng_lab); rec.update(N_top_out=o, N_top=first_int(o), N_top_len=L)
    for k in S:
        if k not in segf: segf[k] = frames_at(q['video'], seg_secs(k, dur)); segm[k] = meta(seg_secs(k, dur), dur)
    o, L = layout_answer(qq, S, segf, segm, rng_lab); rec.update(C1noN_out=o, C1noN=first_int(o), C1noN_len=L)
    allk_full = [k for k in range(nseg) if len(seg_secs(k, dur)) >= 2]
    allsec = [s for k in allk_full for s in seg_secs(k, dur)]; allfr = frames_at(q['video'], allsec)
    c0d = 64 if args.smoke else C0D
    o, L, n = uniform_answer(qq, allfr, allsec, dur, c0d, qfirst=False); rec.update(C0d_std_out=o, C0d_std=first_int(o), C0d_std_len=L, C0d_nframes=n)
    o, L, n = uniform_answer(qq, allfr, allsec, dur, c0d, qfirst=True); rec.update(C0d_q_out=o, C0d_q=first_int(o), C0d_q_len=L)
    nthr_frames = sum(len(seg_secs(k, dur)) for k in thr)
    o, L, n = uniform_answer(qq, allfr, allsec, dur, nthr_frames, qfirst=True); rec.update(C0m_out=o, C0m=first_int(o), C0m_len=L, C0m_nframes=n)
    del segf, allfr; torch.cuda.empty_cache()
    rec['t_total'] = time.time() - t0; rec['max_mem_GB'] = [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())]
    if args.smoke: outp = outp.replace('/raw/', '/smoke_')
    json.dump(rec, open(outp + '.tmp', 'w'), indent=1); os.replace(outp + '.tmp', outp)
    print('done', q['qid'], 'gt', q['answer'], {c_: rec[c_] for c_ in ['N_thr', 'N_top', 'C1noN', 'C0d_std', 'C0d_q', 'C0m']},
          'nseg', len(allk), 'thr', len(thr), 'pos>0.5', rec['n_pos_over_0.5'], 'fmt', rec['top_token_is_yes_or_no'], '%.0fs' % rec['t_total'], 'mem', rec['max_mem_GB'], flush=True)
print('ALL_DONE', flush=True)

