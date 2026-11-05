
import json, random, torch
a = torch.load('runs/c6_time/ckpt.pt', map_location='cpu', weights_only=False)['args']; print({k: a.get(k) for k in ['samples', 'n_train', 'max_post', 'init']})
a2 = torch.load(a['init'], map_location='cpu', weights_only=False).get('args', {}) if a.get('init') else {}; print('init args', {k: a2.get(k) for k in ['samples', 'n_train', 'max_post', 'init']})
ALL = json.load(open('data/interrupt_train.json')); used = set()
for aa in [a, a2]:
    if aa.get('samples') and 'interrupt' in aa['samples']:
        SM = [s for s in ALL if s.get('post', 0) <= aa.get('max_post', 240)]; random.Random(0).shuffle(SM); used |= {s['qid'] for s in SM[:aa.get('n_train', 800)]}
rest = [s for s in ALL if s['qid'] not in used and s.get('post', 0) >= 120]
random.Random(7).shuffle(rest); H = rest[:900]; json.dump(H, open('data/interrupt_heldout.json', 'w'))
print('used', len(used), 'held-out pool', len(rest), 'saved', len(H))
