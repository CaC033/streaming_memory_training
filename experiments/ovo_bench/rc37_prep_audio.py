"""ovo-37 CPU step: cut the 16 kHz mono audio segments for every planned question: own = own video [s0, s1]; other = donor video
[off, off + (s1 - s0)] (equal length). Saved as int16 .npy under --outdir; per-segment RMS and length to --outdir/_audio_index.json."""
import os, json, argparse, numpy as np
from decord import AudioReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--plan', required=True); ap.add_argument('--outdir', required=True); args = ap.parse_args()
VR = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw'; SR = 16000
plan = json.load(open(args.plan)); os.makedirs(args.outdir, exist_ok=True)
need = {}
for p in plan:
    L = int(round((p['s1'] - p['s0']) * SR))
    need.setdefault(p['video'], []).append((p['id'], 'own', int(round(p['s0'] * SR)), L))
    need.setdefault(p['donor'], []).append((p['id'], 'other', int(round(p['donor_off'] * SR)), L))
idx = {}
for v in sorted(need):
    try:
        a = AudioReader(f'{VR}/{v}.mp4', ctx=cpu(0), sample_rate=SR, mono=True)[:].asnumpy().reshape(-1).astype(np.float32)
    except Exception as e:
        print('NO_AUDIO', v, repr(e)[:100], flush=True); a = np.zeros(0, np.float32)
    for qid, kind, st, L in need[v]:
        seg = a[st:st + L]; short = L - len(seg)
        if short > 0: seg = np.concatenate([seg, np.zeros(short, np.float32)])
        np.save(f'{args.outdir}/{qid}_{kind}.npy', (np.clip(seg, -1, 1) * 32767).astype(np.int16))
        idx[f'{qid}_{kind}'] = dict(video=v, start=st, n=L, padded=int(max(0, short)), rms=round(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0, 5), total=len(a))
    print(v, len(a) / SR, 's', len(need[v]), 'segments', flush=True)
json.dump(idx, open(f'{args.outdir}/_audio_index.json', 'w')); print('ALL_DONE', flush=True)
