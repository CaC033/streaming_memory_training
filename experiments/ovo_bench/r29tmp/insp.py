
import torch, json
d = torch.load('results/lvb_kvcodec/k2FIFQIYBvA.pt', map_location='cpu', weights_only=False)
print(sorted(d.keys()))
print('layers', d['layers'], 'P', d['P'], 'nchunks', d['nchunks'], 'N', len(d['kind']))
print({int(t): int((d['kind']==t).sum()) for t in (0,1,2,4)})
print('K', d['K'][0].shape, d['K'][0].dtype, 'Kpre', d['Kpre'][0].shape, d['Kpre'][0].dtype, 'V', d['V'][0].shape)
q = d['questions'][0]; print(sorted(q.keys())); L0 = d['layers'][0]
print('q', q['q'][L0].shape, q['q'][L0].dtype, 'qkv', q['qkv'][L0][0].shape, 'qpos', q['qpos'].shape, q['qpos'][0,:3], 'kpos', d['pos'][:, -3:])
st = d['kind']==1; print('store chk range', int(d['chk'][st].min()), int(d['chk'][st].max()), 'cnt mean', float(d['cnt'][st].float().mean()), 'isv store', float(d['isv'][st].float().mean()))
print('sink chk', d['chk'][d['kind']==0].tolist(), 'score store q', d['score'][st].quantile(torch.tensor([0.,.5,.875,1.])).tolist())
print('pending', int((d['kind']==4).sum()), 'recent chk', int(d['chk'][d['kind']==2].min()))

