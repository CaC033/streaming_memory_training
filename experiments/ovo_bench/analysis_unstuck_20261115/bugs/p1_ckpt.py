
import torch, math, json, os, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def ld(p): return torch.load(f'{B}/{p}', map_location='cpu', weights_only=False)
out = {}
# ---- projector
ck = ld('results/r104/warm/final.pt'); print('r104 final.pt keys:', {k: (tuple(v.shape), str(v.dtype)) for k, v in ck.items()})
# ---- LoRA checkpoints
paths = {'118L': 'results/r118/L/final.pt', '118PL': 'results/r118/PL/final.pt', '121D': 'results/r121/D/final.pt', '121Dft': 'results/r121/Dft/final.pt',
         '122L100': 'results/r122/L_100/final.pt', '122L25': 'results/r122/L_25/final.pt', '122L50': 'results/r122/L_50/final.pt', '122PC100': 'results/r122/PC_100/final.pt',
         '118L_step0': 'results/r118/L/val_step0.pt', '121Dft_step0': 'results/r121/Dft/val_step0.pt'}
CK = {}
for n, p in paths.items():
    if not os.path.exists(f'{B}/{p}'): print('MISSING', p); continue
    st = ld(p); CK[n] = st; lo = st['lora']
    ks = sorted(lo); nA = sum(k.endswith('.A') for k in ks); nB = sum(k.endswith('.B') for k in ks)
    bn = math.sqrt(sum(float(v.float().pow(2).sum()) for k, v in lo.items() if k.endswith('.B'))); an = math.sqrt(sum(float(v.float().pow(2).sum()) for k, v in lo.items() if k.endswith('.A')))
    bz = sum(int(float(v.abs().max()) == 0) for k, v in lo.items() if k.endswith('.B'))
    print(f"{n:13s} top-keys {sorted(k for k in st if k != 'lora')} step {st.get('step')} arm {st.get('arm')} lora tensors {len(ks)} (A {nA}, B {nB}) |B|_F {bn:.4f} |A|_F {an:.3f} B-all-zero tensors {bz} proj_in_ckpt {'proj' in st}")
print('lora key names (118L):', sorted(CK['118L']['lora'])[:6], '...')
print('shapes:', {k: tuple(v.shape) for k, v in list(CK['118L']['lora'].items())[:4]})
# the names m110lora.load expects: lora.<li>.<k_proj|v_proj>.<A|B> for li in FULL
exp = sorted(f'lora.{li}.{nm}.{w}' for li in (3, 7, 11, 15, 19, 23) for nm in ('k_proj', 'v_proj') for w in ('A', 'B'))
for n in CK: print(n, 'key set == expected 24 names:', sorted(CK[n]['lora']) == exp)
def dist(a, b, suf):
    num = math.sqrt(sum(float((a[k].float() - b[k].float()).pow(2).sum()) for k in a if k.endswith(suf))); den = math.sqrt(sum(float(b[k].float().pow(2).sum()) for k in b if k.endswith(suf)))
    return num, den
def dW(lo):   # effective delta weight per module = B @ A
    return {k[:-2]: lo[k[:-2] + '.B'].float() @ lo[k[:-2] + '.A'].float() for k in lo if k.endswith('.A')}
def cmpW(a, b):
    wa, wb = dW(CK[a]['lora']), dW(CK[b]['lora']); num = math.sqrt(sum(float((wa[k] - wb[k]).pow(2).sum()) for k in wa)); na = math.sqrt(sum(float(wa[k].pow(2).sum()) for k in wa)); nb = math.sqrt(sum(float(wb[k].pow(2).sum()) for k in wb))
    cos = sum(float((wa[k] * wb[k]).sum()) for k in wa) / (na * nb + 1e-30); return dict(norm_a=round(na, 4), norm_b=round(nb, 4), diff=round(num, 4), cos=round(cos, 4))
for a, b in (('118L', '121Dft'), ('118L', '121D'), ('118L', '122L100'), ('121Dft_step0', '118L'), ('122L25', '122L100'), ('122L50', '122L100'), ('118L', '118PL'), ('118L', '122PC100')):
    if a in CK and b in CK: print(f'effective dW (B@A) {a} vs {b}:', cmpW(a, b), '| A diff/norm', tuple(round(x, 4) for x in dist(CK[a]['lora'], CK[b]['lora'], '.A')))
# A at init (m110lora rule, seed 110) vs step0 checkpoint and vs final
g = torch.Generator().manual_seed(110); A0 = {}
shapes = {k: v.shape for k, v in CK['118L']['lora'].items()}
for li in (3, 7, 11, 15, 19, 23):
    for nm in ('k_proj', 'v_proj'):
        r, din = shapes[f'lora.{li}.{nm}.A']; a = torch.empty(r, din, dtype=torch.float32); a.uniform_(-1 / math.sqrt(din), 1 / math.sqrt(din), generator=g); A0[f'lora.{li}.{nm}.A'] = a
for n in ('118L_step0', '118L', '121D', '121Dft', '122L100'):
    if n in CK: d = math.sqrt(sum(float((CK[n]['lora'][k].float() - A0[k]).pow(2).sum()) for k in A0)); print(f'{n}: |A - A_init(seed110)|_F = {d:.4f}  (|A_init| = {math.sqrt(sum(float(v.pow(2).sum()) for v in A0.values())):.3f})')
# per-module B norms of the checkpoint used in the system test (121Dft)
print('121Dft per-module |B|_F:', {k[5:-2]: round(float(v.float().norm()), 3) for k, v in CK['121Dft']['lora'].items() if k.endswith('.B')})
print('118L   per-module |B|_F:', {k[5:-2]: round(float(v.float().norm()), 3) for k, v in CK['118L']['lora'].items() if k.endswith('.B')})
# projector in PL / PC checkpoints vs r104
for n in ('118PL', '122PC100'):
    if n in CK and 'proj' in CK[n]:
        pj = CK[n]['proj']; print(n, 'proj keys', sorted(pj), 'rel change vs r104:', {k: round(float((pj[k].float() - ck[k].float()).norm() / ck[k].float().norm()), 4) for k in pj if k in ck})
print('VIS_RMS r104', float(ck['VIS_RMS']), {n: CK[n].get('VIS_RMS') for n in ('118L', '121Dft', '122PC100') if n in CK})
