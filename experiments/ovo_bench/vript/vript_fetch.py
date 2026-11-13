"""ovo-104 data step 2: fetch the selected Vript videos (single zip members via HTTP Range) and their cut_meta.json.
--part/--nparts split by zip (one zip opened once per worker). Output: data/vript/raw/<vid>.mp4 (size checked), data/vript/cutmeta/<vid>.json."""
import os, sys, json, time, argparse, collections, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vript_zip import open_zip
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript'; os.makedirs(f'{D}/raw', exist_ok=True); os.makedirs(f'{D}/cutmeta', exist_ok=True)
sel = json.load(open(f'{D}/sel600.json')); byz = collections.defaultdict(list)
for x in sel: byz[x['zip']].append(x)
zs = sorted(byz)[args.part::args.nparts]
if args.limit: zs = zs[:args.limit]
t0 = time.time(); nb = 0; done = 0
for z in zs:
    todo = [x for x in byz[z] if not os.path.exists(f"{D}/raw/{x['vid']}.mp4")]
    if todo:
        for k in range(5):
            try:
                zf = open_zip(f'vript_long_videos/video_{z}_of_1095.zip'); names = {n.rsplit('/', 1)[-1]: n for n in zf.namelist()}
                for x in todo:
                    tmp = f"{D}/raw/{x['vid']}.mp4.part"
                    with zf.open(names[x['member']]) as src, open(tmp, 'wb') as dst: shutil.copyfileobj(src, dst, 64 << 20)
                    assert os.path.getsize(tmp) == x['bytes'], (x['vid'], os.path.getsize(tmp), x['bytes'])
                    os.replace(tmp, f"{D}/raw/{x['vid']}.mp4"); nb += x['bytes']; done += 1
                break
            except Exception as e:
                print('retry', z, repr(e)[:200], flush=True); time.sleep(30 * (k + 1))
                todo = [x for x in byz[z] if not os.path.exists(f"{D}/raw/{x['vid']}.mp4")]
    todo = [x for x in byz[z] if not os.path.exists(f"{D}/cutmeta/{x['vid']}.json")]
    if todo:
        for k in range(5):
            try:
                zc = open_zip(f'vript_long_videos_clips/clips_{z}_of_1095.zip'); names = {n.rsplit('/', 1)[-1]: n for n in zc.namelist()}
                for x in todo:
                    d = json.loads(zc.read(names[f"{x['vid']}_cut_meta.json"])); json.dump(d, open(f"{D}/cutmeta/{x['vid']}.json", 'w'))
                break
            except Exception as e:
                print('retry clips', z, repr(e)[:200], flush=True); time.sleep(30 * (k + 1))
    print('zip', z, 'videos done', done, 'GB', round(nb / 1e9, 1), 'MB/s', round(nb / 1e6 / (time.time() - t0), 1), flush=True)
print('FETCH_DONE', flush=True)
