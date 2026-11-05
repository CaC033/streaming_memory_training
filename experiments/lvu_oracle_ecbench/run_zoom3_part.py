import json, os, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in 'ABCD'}
PART, NP = int(os.environ['SLURM_ARRAY_TASK_ID']), int(os.environ['NPARTS'])
prev = {r['uid'] for r in json.load(open('results/lvb_howmany_zoom_long.json'))}
Q = [q for q in json.load(open('data/lvb_howmany.json')) if q['b'] - q['a'] > 600 and q['uid'] not in prev][PART::NP]
os.makedirs('results/zoom_long_parts', exist_ok=True); OUT = f'results/zoom_long_parts/part{PART}.json'
out = json.load(open(OUT)) if os.path.exists(OUT) else []; done = {r['uid'] for r in out}
for q in Q:
    if q['uid'] in done: continue
    rec = dict(uid=q['uid'], answer=q['answer'], len=q['b'] - q['a'])
    full = np.load(f"data/zoom3/{q['uid']}.npy", mmap_mode='r'); info = json.load(open(f"data/zoom3/{q['uid']}.json")); dur = info['duration']
    for name, step in [('every3', 3), ('every2', 2), ('all', 1)]:
        arr = np.ascontiguousarray(full[::step]); secs = info['secs'][::step]
        content = [{'type': 'video'}, {'type': 'text', 'text': q['question'] + "\nAnswer with the option's letter from the given choices directly."}]
        txt = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        vm = VideoMetadata(total_num_frames=int(dur * 10), fps=10.0, frames_indices=[int(s * 10) for s in secs], duration=dur, video_backend='torchcodec')
        rec[name + '_frames'] = len(secs)
        try:
            inp = proc(text=[txt], videos=[arr], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to('cuda')
            rec[name + '_tokens'] = int(inp['input_ids'].shape[1])
            with torch.no_grad(): lg = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            rec[name] = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().tolist()
        except torch.cuda.OutOfMemoryError:
            rec[name] = None; print('OOM', q['uid'], name, flush=True)
        inp = None; torch.cuda.empty_cache()
        print(q['uid'], name, rec[name + '_frames'], rec.get(name + '_tokens'), 'peakGB', round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
    out.append(rec); json.dump(out, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
print('done', len(out))


