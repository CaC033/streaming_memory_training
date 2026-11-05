"""ovo-59 step 2: per video, three online LoRAs trained on the same questions in time order (2 AdamW steps each, lr 1e-4, clip 1.0):
hard = wrong options are real answers from earlier moments of the same video; fab = wrong options made up by the model; shuf = hard options, target = an option from another moment."""
import os, sys, json, time, argparse, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r59lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--videos', default=''); ap.add_argument('--qa', default='results/r59/qa'); ap.add_argument('--out', default='results/r59/lora')
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
vids = args.videos.split(':') if args.videos else json.load(open('data/qsel51.json'))['videos']; vids = vids[args.part::args.nparts]
print('lora params', L.load_model(), torch.cuda.get_device_name(), flush=True)
for v in vids:
    D = json.load(open(f'{args.qa}/{v}.json')); tr, ev = L.build_sets(D, v)
    for var in ['hard', 'fab', 'shuf']:
        fo = f'{args.out}/{v}_{var}.pt'
        if os.path.exists(fo): continue
        items = [(d['fab'] if var == 'fab' else d['hard'], d['c_' + var]) for d in tr]
        t0 = time.time(); ls = L.train_seq(items)
        torch.save(dict(lora=L.lora_get(), loss=ls, n=len(items), sec=time.time() - t0), fo + '.tmp'); os.replace(fo + '.tmp', fo)
        k = max(1, len(ls) // 10)
        print(v, var, len(items), 'q', 'loss first/last 10%', round(sum(ls[:k]) / k, 3), round(sum(ls[-k:]) / k, 3), round(time.time() - t0, 1), 's', flush=True)
print('ALL_DONE', flush=True)
