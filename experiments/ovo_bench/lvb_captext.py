"""Text-only check of self-caption quality on LVBench (no video). For each question, frozen Qwen3.5-9B answers from text only:
  q_only                       question + options
  <set>:ret12                  12 captions retrieved by TF-IDF (same rule and format as ovo_stream7 cap_text) + question
  <set>:all                    every caption of the video in time order + question
  <set>:evidence               captions whose 16 s span overlaps the annotated evidence span (nearest span if none) + question (diagnostic)
<set> = old (results/lvb_cap, 320x240) and hr (results/lvb_cap_hr, ~768 tokens per frame pair). Letter-probability scoring as ovo_stream7.
Output results/lvb_captext/p{part}.jsonl, one row per question (resume by id)."""
import os, sys, json, math, re, collections, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--videos', default='')
ap.add_argument('--sets', default='old,hr'); ap.add_argument('--out', default='results/lvb_captext')
args = ap.parse_args()
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc import model, proc, LET, LETTERS, DEV
MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results'
DIRS = {'old': f'{MS}/lvb_cap', 'hr': f'{MS}/lvb_cap_hr'}
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
V = sorted({x['video_rel'] for x in Q})
mine = args.videos.split(',') if args.videos else V[args.part::args.nparts]
os.makedirs(args.out, exist_ok=True); OUT = f'{args.out}/p{args.part}.jsonl' if not args.videos else f'{args.out}/smoke.jsonl'
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def tf_scores(texts, q):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d_ in docs for w in d_); qw = set(tok(q))
    return np.array([sum((d_[w] / max(1, sum(d_.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d_) for d_ in docs], float)
def tfidf_top(texts, q, k): return sorted(np.argsort(tf_scores(texts, q))[::-1][:k].tolist())
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
HEAD = 'Notes written while watching earlier parts of the video:\n'
@torch.no_grad()
def score(notes, x):
    msg = [{'role': 'user', 'content': [{'type': 'text', 'text': notes + qtext(x) + "\nAnswer with the option's letter from the given choices directly."}]}]
    t = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = proc.tokenizer(t, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV)
    g = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
    return torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu(), ids.shape[1]
for v in mine:
    qs = [x for x in Q if x['video_rel'] == v and x['id'] not in done]
    if not qs: continue
    C = {s_: json.load(open(f'{DIRS[s_]}/{v}.json')) for s_ in args.sets.split(',')}
    rows = []
    for x in qs:
        r = dict(id=x['id'], video=v, task=x['task'], gt=x['gt'], res={}, ntok={})
        lg, n = score('', x); r['res']['q_only'] = [round(float(t), 4) for t in lg]; r['ntok']['q_only'] = n
        for s_, Cs in C.items():
            T = [f"From {mmss(a)} to {mmss(b)}: {c.strip()}" for (a, b), c in zip(Cs['chunk_times'], Cs['captions']) if b <= x['realtime'] + 1e-6]
            spans = [tuple(t) for t in Cs['chunk_times']][:len(T)]
            ea, eb = sorted([float(x['ev_a']), float(x['ev_b'])]) if x.get('ev_a') is not None else (None, None)
            ev = [j for j, (a, b) in enumerate(spans) if ea is not None and b > ea and a < eb] or ([min(range(len(spans)), key=lambda j: abs(spans[j][0] - ea))] if ea is not None else [])
            for nm, sel in [('ret12', tfidf_top(T, qtext(x), 12)), ('all', list(range(len(T)))), ('evidence', ev)]:
                if not sel: continue
                lg, n = score(HEAD + '\n'.join(T[i] for i in sel) + '\n', x)
                r['res'][f'{s_}:{nm}'] = [round(float(t), 4) for t in lg]; r['ntok'][f'{s_}:{nm}'] = n
        rows.append(json.dumps(r))
    fo.write(''.join(l + '\n' for l in rows)); fo.flush(); print(v, len(rows), flush=True)
print('ALL_DONE', flush=True)
