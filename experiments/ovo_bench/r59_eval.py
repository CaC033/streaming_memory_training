"""ovo-59 step 3 (one job, all conditions in the same process): closed-book held-out self-test.
Sets: R = reworded trained facts (distractors = other moments' trained answers); N = untrained facts (distractors = other moments' untrained answers); T = trained questions verbatim.
Conditions: none / own (hard) / other (hard LoRA of the next video by length) / fab / shuf."""
import os, sys, json, time, argparse, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r59lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--videos', default=''); ap.add_argument('--qa', default='results/r59/qa'); ap.add_argument('--lora', default='results/r59/lora'); ap.add_argument('--out', default='results/r59/eval.jsonl'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
args = ap.parse_args()
vids = args.videos.split(':') if args.videos else json.load(open('data/qsel51.json'))['videos']
Ds = {v: json.load(open(f'{args.qa}/{v}.json')) for v in vids}
order = sorted(vids, key=lambda v: (len(Ds[v]['captions']), v)); OTHER = {v: order[(i + 1) % len(order)] for i, v in enumerate(order)}
if len(vids) == 1: OTHER = {vids[0]: None}
todo = vids[args.part::args.nparts]
L.load_model(); print(torch.cuda.get_device_name(), flush=True)
done = set(json.loads(l)['video'] for l in open(args.out)) if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
for v in todo:
    if v in done: continue
    t0 = time.time(); tr, ev = L.build_sets(Ds[v], v)
    conds = {'none': None, 'own': f'{v}_hard', 'fab': f'{v}_fab', 'shuf': f'{v}_shuf'}
    if OTHER[v]: conds['other'] = f'{OTHER[v]}_hard'
    res = {}
    for cn, f in conds.items():
        if f: L.lora_set(torch.load(f'{args.lora}/{f}.pt')['lora'])
        res[cn] = {s: [L.score(x['text'], f is not None) for x in ev[s]] for s in ev}
    rec = dict(video=v, other=OTHER[v], n_train=len(tr), sets={s: [dict(t=x['t'], type=x['type'], c=x['c'], latest=x['latest'], src=x['src'], lp={cn: res[cn][s][i] for cn in res}) for i, x in enumerate(ev[s])] for s in ev})
    fo.write(json.dumps(rec) + '\n'); fo.flush()
    print(v, {s: len(ev[s]) for s in ev}, round(time.time() - t0, 1), 's', flush=True)
print('ALL_DONE', flush=True)
