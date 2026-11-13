"""Rebuild experiments/ovo_bench/data/lvb_full_stream.jsonl from tasks/T001_data/lvb_full_stream.jsonl (no paths) by adding
'video' = <LVBENCH_DIR>/<video_rel>.mp4 right after 'track'. Usage: python restore_lvb.py <in> <out> <LVBENCH_DIR>"""
import sys, json
src, dst, vd = sys.argv[1], sys.argv[2], sys.argv[3].rstrip('/')
with open(dst, 'w', encoding='utf-8') as f:
    for l in open(src, encoding='utf-8'):
        q = json.loads(l); o = {}
        for k, v in q.items():
            o[k] = v
            if k == 'track': o['video'] = f"{vd}/{q['video_rel']}.mp4"
        f.write(json.dumps(o, ensure_ascii=False) + '\n')
