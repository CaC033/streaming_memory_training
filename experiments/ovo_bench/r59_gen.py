"""ovo-59 step 1: from each 16 s high-resolution self-caption (memory_splice/results/lvb_cap_hr), Qwen3.5-9B (text only, greedy) writes 4 typed facts
as questions (+ a reworded question, a short answer, 3 made-up wrong answers). Output results/r59/qa/<video>.json with raw text and parsed items."""
import os, json, re, time, argparse, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
ap = argparse.ArgumentParser(); ap.add_argument('--videos', default=''); ap.add_argument('--out', default='results/r59/qa'); ap.add_argument('--bs', type=int, default=48); ap.add_argument('--max_chunks', type=int, default=0)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
CAP = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap_hr'
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); tok = proc.tokenizer; tok.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
INSTR = ('Below is a description of a 16-second clip from a longer video.\nDescription: {d}\n\n'
         'Write 4 different facts stated in this description, each as a multiple-choice question. Prefer specific details (people, clothing, objects, colors, actions, on-screen text, numbers, places). '
         'For each fact give: its type (one word from: person, object, action, text, color, place, number), a question, the same question reworded with different words, '
         'the correct answer (at most 6 words), and three wrong answers of the same kind (each at most 6 words). Use exactly this format:\n'
         'F1 type: <type>\nF1 question: <question>\nF1 reworded: <question>\nF1 answer: <answer>\nF1 wrong: <wrong>; <wrong>; <wrong>\n'
         'F2 type: ...\n(and so on up to F4)')
TYPES = ['person', 'object', 'action', 'text', 'color', 'place', 'number']
def prompt(d): return tok.apply_chat_template([{'role': 'user', 'content': INSTR.format(d=d)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def parse(s):
    out = []
    for k in range(1, 7):
        g = {f: re.search(rf'F{k}\s*{f}\s*:\s*(.+)', s, re.I) for f in ['type', 'question', 'reworded', 'answer', 'wrong']}
        if not all(g.values()): continue
        ty = g['type'].group(1).strip().lower().strip('.* '); ty = next((t for t in TYPES if t in ty), 'other')
        w = [x.strip().strip('.') for x in g['wrong'].group(1).split(';') if x.strip()]
        out.append(dict(type=ty, q=g['question'].group(1).strip(), q2=g['reworded'].group(1).strip(), a=g['answer'].group(1).strip().strip('.'), w=w[:3]))
    return out
vids = args.videos.split(':') if args.videos else json.load(open('data/qsel51.json'))['videos']
for v in vids:
    fo = f'{args.out}/{v}.json'
    if os.path.exists(fo): print('skip', v, flush=True); continue
    C = json.load(open(f'{CAP}/{v}.json')); caps = C['captions'][:args.max_chunks] if args.max_chunks else C['captions']
    t0 = time.time(); gens = [None] * len(caps); order = np.argsort([len(x) for x in caps])
    for j in range(0, len(order), args.bs):
        b = order[j:j + args.bs].tolist(); enc = tok([prompt(caps[i]) for i in b], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad(): o = model.generate(**enc, max_new_tokens=520, do_sample=False)
        for i, row in zip(b, o): gens[i] = tok.decode(row[enc['input_ids'].shape[1]:], skip_special_tokens=True)
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from r59lib import parse as parse2
    items = [parse2(g) for g in gens]
    tmp = fo + '.tmp'; json.dump(dict(video=v, chunk_times=C['chunk_times'][:len(caps)], captions=caps, raw=gens, items=items, sec_per_chunk=round((time.time() - t0) / len(caps), 3)), open(tmp, 'w')); os.replace(tmp, fo)
    print(v, len(caps), 'chunks', sum(len(x) for x in items), 'items', round((time.time() - t0) / len(caps), 3), 's/chunk', flush=True)
print('ALL_DONE', flush=True)
