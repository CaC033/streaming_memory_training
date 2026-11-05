import json, numpy as np, collections
R = [json.loads(l) for l in open('results/lvb_ttt_smoke3/p0.jsonl')]; Q = [r for r in R if r['kind'] == 'q']; T = [r for r in R if r['kind'] == 'ttt']
print('questions', len(Q)); ks = list(dict.fromkeys(k for r in Q for k in r['res']))
for k in ks:
    rr = [r for r in Q if k in r['res']]; pred = [int(np.argmax(r['res'][k])) for r in rr]
    acc = np.mean([p == 'ABCD'.index(r['answer']) for p, r in zip(pred, rr)]); share = max(collections.Counter(pred).values()) / len(pred)
    print(f'{acc:.3f}  top-letter share {share:.2f}  n={len(rr)}  {k}')
def gap(a, b):
    return np.mean([np.abs(np.array(r['res'][a]) - np.array(r['res'][b])).mean() for r in Q if a in r['res'] and b in r['res']])
print('mean |logit diff| store vs no store, without LoRA:', round(gap('window + visual store 5%', 'window only'), 3))
print('mean |logit diff| store vs no store, with online LoRA:', round(gap('window + visual store + caption LoRA (online)', 'window + caption LoRA (online)'), 3))
print('mean |logit diff| own vs other LoRA (with store):', round(gap('window + visual store + caption LoRA (online)', 'window + visual store + caption LoRA (online, other video)'), 3))
for t in T: print(t)
