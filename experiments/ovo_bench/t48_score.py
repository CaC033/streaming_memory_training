"""ovo-48 scoring (GPU, text only, no frames). Frozen Qwen3.5-9B answers from the record text built by t48_build.py
(results/t48/inputs.jsonl) + question + options; prompt and letter-probability scoring identical to lvb_captext.py
(HEAD + text + newline + question/options + instruction; enable_thinking=False). q_only is the same prompt as lvb_captext q_only.
Output results/t48/p{part}.jsonl, one row per question (all readings), resumable by id."""
import os, sys, json, argparse, torch
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--out', default='results/t48'); ap.add_argument('--repeat_full', type=int, default=0)
args = ap.parse_args()
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc import model, proc, LET, LETTERS, DEV
I = [json.loads(l) for l in open('results/t48/inputs.jsonl')]
Q = {json.loads(l)['id']: json.loads(l) for l in open('data/lvb_full_stream.jsonl')}
V = sorted({r['video'] for r in I})
mine = args.videos.split(',') if args.videos else V[args.part::args.nparts]
OUT = f'{args.out}/p{args.part}.jsonl' if not args.videos else f'{args.out}/smoke.jsonl'
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
HEAD = 'Notes written while watching earlier parts of the video:\n'
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
@torch.no_grad()
def score(notes, x):
    msg = [{'role': 'user', 'content': [{'type': 'text', 'text': notes + qtext(x) + "\nAnswer with the option's letter from the given choices directly."}]}]
    t = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = proc.tokenizer(t, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV)
    g = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
    return torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu(), ids.shape[1]
print('gpu', torch.cuda.get_device_name(0), '| videos', len(mine), flush=True)
for v in mine:
    rows = []
    for r in [r for r in I if r['video'] == v and r['id'] not in done]:
        x = Q[r['id']]; o = dict(id=r['id'], video=v, task=r['task'], gt=r['gt'], res={}, ntok={})
        for k, txt in r['texts'].items():
            lg, n = score('' if txt is None else HEAD + txt + '\n', x)
            o['res'][k] = [round(float(t), 4) for t in lg]; o['ntok'][k] = n
        if args.repeat_full:
            lg, n = score(HEAD + r['texts']['full'] + '\n', x); o['res']['full_repeat'] = [round(float(t), 4) for t in lg]
        rows.append(json.dumps(o))
    fo.write(''.join(l + '\n' for l in rows)); fo.flush(); print(v, len(rows), flush=True)
print('ALL_DONE', flush=True)
