"""Self-generated QA for the text-TTT memory: for each self-caption (lvb_cap.py), Qwen3.5-9B (text only) writes 2 four-option questions about that clip.
Options are shuffled with a fixed seed and the answer letter recomputed, so answer letters are balanced. Saves per video: qas[chunk] = [(question_with_options, letter)]."""
import os, json, re, time, argparse, zlib, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
ap = argparse.ArgumentParser(); ap.add_argument('--cap', default='results/lvb_cap'); ap.add_argument('--out', default='results/lvb_selfqa'); ap.add_argument('--videos', default=''); ap.add_argument('--bs', type=int, default=32)
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
MODEL = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(MODEL); tok = proc.tokenizer; tok.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
INSTR = ('Below is a description of a short clip from a longer video.\nDescription: {d}\n\nWrite 2 different multiple-choice questions that can be answered from this description '
         '(about people, objects, actions, setting, text or numbers). Each question has 4 options and one correct answer. Use exactly this format:\n'
         'Q1: <question>\nA1: <correct answer>\nW1: <wrong option>; <wrong option>; <wrong option>\nQ2: <question>\nA2: <correct answer>\nW2: <wrong option>; <wrong option>; <wrong option>')
def prompt(d): return tok.apply_chat_template([{'role': 'user', 'content': INSTR.format(d=d)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def parse(s, rng):
    out = []
    for blk in re.split(r'\n(?=Q\d\s*:)', '\n' + s)[1:3] if re.search(r'Q\d\s*:', s) else []:
        q = re.search(r'Q\d\s*:\s*(.+)', blk); a = re.search(r'A\d\s*:\s*(.+)', blk); w = re.search(r'W\d\s*:\s*(.+)', blk)
        if not (q and a and w): continue
        wr = [x.strip() for x in w.group(1).split(';') if x.strip() and x.strip() != a.group(1).strip()][:3]
        if len(wr) < 3: continue
        opts = [a.group(1).strip()] + wr; perm = rng.permutation(4); opts = [opts[j] for j in perm]; letter = 'ABCD'[int(np.where(perm == 0)[0][0])]
        out.append(('Question: ' + q.group(1).strip() + '\n' + '\n'.join(f'({L}) {o}' for L, o in zip('ABCD', opts)), letter))
    return out
vids = args.videos.split(':') if args.videos else sorted(f[:-5] for f in os.listdir(args.cap) if f.endswith('.json'))
for v in vids:
    fo = f'{args.out}/{v}.json'
    if os.path.exists(fo): continue
    C = json.load(open(f'{args.cap}/{v}.json')); caps = C['captions']; t0 = time.time(); gens = [None] * len(caps)
    order = np.argsort([len(x) for x in caps])
    for j in range(0, len(order), args.bs):
        b = order[j:j + args.bs].tolist(); enc = tok([prompt(caps[i]) for i in b], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad(): o = model.generate(**enc, max_new_tokens=200, do_sample=False)
        for i, row in zip(b, o): gens[i] = tok.decode(row[enc['input_ids'].shape[1]:], skip_special_tokens=True)
    rng = np.random.default_rng(zlib.crc32(v.encode())); qas = [parse(g, rng) for g in gens]
    json.dump(dict(video=v, qas=qas, raw=gens, sec_per_chunk=round((time.time() - t0) / len(caps), 3)), open(fo, 'w'))
    print(v, len(caps), 'chunks', sum(len(x) for x in qas), 'qas', round((time.time() - t0) / len(caps), 3), 's/chunk', flush=True)
print('ALL_DONE', flush=True)
