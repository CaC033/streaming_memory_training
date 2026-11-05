"""Analysis for lvb_textstream.py (ms-56), evalkit on the complete lvb1114 set."""
import sys, json, glob, numpy as np
sys.path.insert(0, '../tools'); from evalkit import Run
R = Run('results/lvb_textstream', 'lvb1114'); R.coverage()
for c in R.conds: print(f'{R.acc(c)}  {c}')
B = 'visual + store'
print('\nread 1: caption KV in the visual pass')
R.gain(B + ' + own caption KV', B, own=B + ' + own caption KV', other=B + ' + other-video caption KV', need=0.02, label='net: + own caption KV - visual + store (need >= +0.02)')
R.diff(B + ' + other-video caption KV', B, 'damage check: + other-video caption KV - visual + store')
print('\nread 2: question also answered in the text stream, log-probs added')
R.gain(B + ', fused with own text stream', B, own=B + ', fused with own text stream', other=B + ', fused with other-video text stream', need=0.02, label='net: fused own - visual + store (need >= +0.02)')
R.diff('text stream alone, own', 'text stream alone, other video', 'text stream alone: own - other')
print('\nreference: retrieved caption text')
R.diff(B + ' + retrieved caption text', B, 'retrieved caption text - visual + store')
R.diff(B + ' + own caption KV', B + ' + retrieved caption text', 'read 1 - retrieved caption text')
R.diff(B + ', fused with own text stream', B + ' + retrieved caption text', 'read 2 - retrieved caption text')
V = [json.loads(l) for f in glob.glob('results/lvb_textstream/p*.jsonl') for l in open(f) if '"kind": "video"' in l]
print('\nvideos', len(V), 'caption KV read own/other', np.mean([v['caption_kv_read'] for v in V], 0).round(0).tolist(), 'store', np.mean([v['caption_store'] for v in V], 0).round(0).tolist(),
      'text last pos < visual mp in', sum(v['text_last_pos'][0] < v['visual_mp'] for v in V), 'videos')
