import json, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in 'ABCD'}
Q = [q for q in json.load(open('data/lvb_howmany.json')) if q['b'] - q['a'] > 30]; out = []
for q in Q:
    rec = dict(uid=q['uid'], answer=q['answer'], len=q['b'] - q['a'])
    for name in ['1fps', '2fps']:
        arr = np.load(f"data/zoom2/{q['uid']}_{name}.npy"); info = json.load(open(f"data/zoom2/{q['uid']}_{name}.json")); dur = info['duration']; secs = info['secs']
        content = [{'type': 'video'}, {'type': 'text', 'text': q['question'] + "\nAnswer with the option's letter from the given choices directly."}]
        txt = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        vm = VideoMetadata(total_num_frames=int(dur * 10), fps=10.0, frames_indices=[int(s * 10) for s in secs], duration=dur, video_backend='torchcodec')
        inp = proc(text=[txt], videos=[arr], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to('cuda')
        with torch.no_grad(): lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        rec[name] = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().tolist(); rec[name + '_frames'] = len(secs); rec[name + '_tokens'] = int(inp['input_ids'].shape[1])
        del inp; torch.cuda.empty_cache()
    out.append(rec)
json.dump(out, open('results/lvb_howmany_zoom_dense.json', 'w')); print('done', len(out))
