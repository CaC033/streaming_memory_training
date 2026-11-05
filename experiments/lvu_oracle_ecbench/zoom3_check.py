import json, re, numpy as np
from torchcodec.decoders import VideoDecoder
Q = {q['uid']: q for q in json.load(open('data/lvb_howmany.json'))}
R = json.load(open('results/lvb_howmany_zoom_long_rows.json'))
frac, dmax, pred_max, true_max, num = [], 0, 0, 0, 0
for r in R:
    q = Q[r['uid']]; d = VideoDecoder(f"data/videos_raw/{q['video']}.mp4").metadata; dur = float(d.duration_seconds or d.end_stream_seconds)
    frac.append(r['len'] / dur)
    opts = re.findall(r'\(([ABCD])\)\s*([^\n(]+)', q['question']); vals = {}
    for L, t in opts:
        m = re.search(r'\d+', t)
        if m: vals[L] = int(m.group())
    if len(vals) == 4:
        num += 1; mx = max(vals, key=vals.get); dmax += mx == 'D'; pred_max += r['p3072'] == mx; true_max += r['ans'] == mx
print('span/video median', round(float(np.median(frac)), 2), 'min', round(min(frac), 2), 'n>=0.9', sum(f >= 0.9 for f in frac))
print('numeric 4-option', num, 'D is largest', dmax, 'pred=largest', pred_max, 'true=largest', true_max)

