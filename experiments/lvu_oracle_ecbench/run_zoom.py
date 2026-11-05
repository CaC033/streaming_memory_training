import os, json, numpy as np, torch, cv2
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in 'ABCD'}
Q = json.load(open('data/lvb_howmany.json')); out = []
for q in Q:
    arr = np.load(f"data/zoom/{q['uid']}.npy"); info = json.load(open(f"data/zoom/{q['uid']}.json")); dur = info['duration']; secs = info['secs']
    rec = dict(uid=q['uid'], video=q['video'], answer=q['answer'], a=q['a'], b=q['b'], n_frames=len(secs))
    for name, width in [('zoom_896', 896), ('zoom_448', 448)]:
        fr = arr if width == arr.shape[2] else np.stack([cv2.resize(x, (width, int(round(x.shape[0] * width / x.shape[1] / 2) * 2)), interpolation=cv2.INTER_AREA) for x in arr])
        content = [{'type': 'video'}, {'type': 'text', 'text': q['question'] + "\nAnswer with the option's letter from the given choices directly."}]
        txt = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        vm = VideoMetadata(total_num_frames=int(dur * 10), fps=10.0, frames_indices=[int(s * 10) for s in secs], duration=dur, video_backend='torchcodec')
        inp = proc(text=[txt], videos=[fr], video_metadata=[vm], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to('cuda')
        with torch.no_grad(): lg = model(**inp, logits_to_keep=1).logits[0, -1].float()
        rec[name] = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in 'ABCD']).log_softmax(0).cpu().numpy().tolist(); rec[name + '_tokens'] = int(inp['input_ids'].shape[1])
    out.append(rec)
json.dump(out, open('results/lvb_howmany_zoom.json', 'w')); print('done', len(out))
