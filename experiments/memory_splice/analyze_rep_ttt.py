import json, numpy as np, sys
R = [json.loads(l) for l in open('results/rep_ttt/rep.jsonl')]
conds = ['base, window only', 'base', 'own LoRA (MLP + attention)', 'other LoRA (MLP + attention)', 'own LoRA (MLP only)', 'other LoRA (MLP only)']
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
out = {}
print('questions', len(R), 'videos', len({r['video'] for r in R}))
for c in conds:
    rs = [r for r in R if c in r['res']]
    if not rs: continue
    acc = np.mean(['ABCD'[int(np.argmax(r['res'][c]['final']))] == r['answer'] for r in rs]); ent = np.mean([r['res'][c]['ent'] for r in rs])
    A = np.array([[r['res'][c]['attn'][str(l)]['last'] for l in FULL] for r in rs])     # (n, 8, 3) store / window / question
    Am = np.array([[r['res'][c]['attn'][str(l)]['mean'] for l in FULL] for r in rs])
    lens = np.array([r['res'][c]['lens'] for r in rs]); cos = np.array([r['cos'][c] for r in rs]) if c in rs[0]['cos'] else None
    out[c] = dict(n=len(rs), acc=acc, ent=ent, last=A.mean(0), mean=Am.mean(0), lens=lens.mean(0), cos=None if cos is None else cos.mean(0))
    print(f'\n{c}: n={len(rs)} acc {acc:.3f} entropy {ent:.3f}')
    print('  answer-position attention share  store / window / question, per full-attention layer:')
    for i, l in enumerate(FULL): print(f'    L{l:2d}  {A.mean(0)[i][0]:.3f} / {A.mean(0)[i][1]:.3f} / {A.mean(0)[i][2]:.3f}    (mean over question tokens {Am.mean(0)[i][0]:.3f} / {Am.mean(0)[i][1]:.3f} / {Am.mean(0)[i][2]:.3f})')
    print('  logit lens p(correct) at layers 8,16,20,24,28,31,32:', [round(float(lens.mean(0)[k]), 3) for k in [7, 15, 19, 23, 27, 30, 31]])
    if cos is not None: print('  cos(base, LoRA) hidden at answer position, layers 1,8,16,24,28,32:', [round(float(cos.mean(0)[k]), 3) for k in [1, 8, 16, 24, 28, 32]])
np.save('results/rep_ttt/summary.npy', out, allow_pickle=True)
