import glob, os, json
from torchcodec.decoders import VideoDecoder
out = {}
for f in sorted(glob.glob('data/videos_raw/*.mp4')):
    m = VideoDecoder(f).metadata; out[os.path.basename(f)[:-4]] = float(m.duration_seconds or m.end_stream_seconds)
json.dump(out, open('data/lvb76_durations.json', 'w')); print(len(out), round(sum(out.values())/3600, 1), 'h total')

