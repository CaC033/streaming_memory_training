
import json, numpy as np, collections, os
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); PK = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']; QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
print('streams_val2:', len(VS), 'keys', sorted(VS[0]), '| picks', len(PK))
s = VS[0]; print('stream0 scalar fields:', {k: v for k, v in s.items() if not isinstance(v, (list, dict))})
print('pieces[0..2]:', json.dumps(s['pieces'][:3])[:700]); print('qs[0..1]:', json.dumps(s['qs'][:2])[:700])
q0 = s['qs'][0]; print('QF entry:', json.dumps({k: (v if not isinstance(v, str) or len(v) < 80 else v[:80]) for k, v in QF[q0['id']].items()})[:900])
BYV = {s['target']: s for s in VS}
print('n distinct targets', len(BYV), 'n streams', len(VS))
for t in PK[:3]:
    s = BYV[t]; p = BYV[s['partner']]
    print('target', t, 'nT', s['nT'], 'pieces', [(pc['stem'], pc['source'], pc['nseg']) for pc in s['pieces']]); print('  partner', s['partner'], 'nT', p['nT'], 'pieces', [(pc['stem'], pc['source'], pc['nseg']) for pc in p['pieces']])
