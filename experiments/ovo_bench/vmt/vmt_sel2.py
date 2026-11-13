"""ovo-111: eligible validation videos (transcode, nC <= 1500 s, >= 3 multiple-choice questions) not yet encoded -> data/vmt/sel_val2.json."""
import json, os, collections
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
Q = json.load(open(f'{D}/data/vmt/qa_final.json')); nmc = collections.Counter(x['stem'] for x in Q); info = {x['stem']: x for x in Q}
el = [s for s, x in info.items() if x['split'] == 'val' and x['nC'] <= 1500 and nmc[s] >= 3]
have = lambda s, src: os.path.exists(f'{D}/results/r106/tiles/{s}.npz' if src == 'Panda-70M' else f'{D}/results/r111/tiles/{s}.npz') and os.path.exists(f'{D}/results/r111/text/{s}.npz')
new = [dict(stem=s, path=info[s]['path'], split='val', role='target', source=info[s]['source'], nC=info[s]['nC'], n_mc=nmc[s]) for s in sorted(el) if not have(s, info[s]['source'])]
json.dump(new, open(f'{D}/data/vmt/sel_val2.json', 'w')); print('VAL2 eligible', len(el), 'to encode', len(new), 'seconds', sum(x['nC'] for x in new))
