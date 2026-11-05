import json, numpy as np
R = [json.loads(l) for l in open('results/rep_textstream/rep.jsonl')]
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; names = ['caption store', 'caption window', 'visual store', 'visual window', 'question']
print('questions', len(R), 'videos', len({r['video'] for r in R}))
for c in ['visual + store', '+ own caption KV', '+ other caption KV']:
    A = np.array([[r['res'][c]['attn'][str(l)] for l in FULL] for r in R])   # (n, 8, 5)
    acc = np.mean([np.argmax([0]) == 0 for r in R])
    print(f'\n{c}: answer-position attention share per layer (' + ' / '.join(names) + ')')
    for i, l in enumerate(FULL): print(f'  L{l:2d} ' + ' / '.join(f'{x:.3f}' for x in A.mean(0)[i]))
    lens = np.array([r['res'][c]['lens'] for r in R]).mean(0); print('  logit lens p(correct) at layers 8,16,20,24,28,32:', [round(float(lens[k]), 3) for k in [7, 15, 19, 23, 27, 31]])
    if c in R[0]['cos']: cs = np.array([r['cos'][c] for r in R]).mean(0); print('  cos to baseline hidden at layers 8,16,24,32:', [round(float(cs[k]), 3) for k in [8, 16, 24, 32]])
