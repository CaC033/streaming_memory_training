"""ovo-125 shared code (exec'd by m125n.py / m125.py after they parsed their own arguments and set HERE). Uses m118.py unchanged as a library
(snapshot results/r125/m118_snapshot.py; through it the m117 definitions: lm, model, setB, writeX, write1, read1, reset, c0, desc_ce, DP, QMP, GWS,
Proj100, load_proj100, lvb_items, cap_eval ...). No LoRA anywhere in ovo-125: every write is done with the LoRA switched off.
ceB = batched teacher-forced mean per-token cross-entropy of token lists read after the description prompt DP from position mp + 1, optionally with
per-row segment entries E (the batched read of m118.readX / ovo-122 descB, generalised to return one value per row)."""
import os, sys, json, shutil
OD = f'{HERE}/results/r125'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m118.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r125']; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
NODE = os.environ.get('SLURMD_NODENAME', ''); _TID = {}
def tid(s):
    if s not in _TID: _TID[s] = proc.tokenizer.encode(s, add_special_tokens=False)
    return _TID[s]
def ceB(tgs, mp, E=None):
    b = len(tgs); idl = [DP + t[:-1] for t in tgs]; L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0
    try:
        p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}
    hs = torch.cat([H[i, len(DP) - 1:len(t)] for i, t in enumerate(idl)]); ce = F2.cross_entropy(model.lm_head(hs).float(), torch.tensor([x for t in tgs for x in t], device=DEV), reduction='none')
    return torch.stack([c_.mean() for c_ in ce.split([len(t) for t in tgs])])
VIS_RMS = json.load(open(f'{B}/results/r104/warm/vis_rms.json'))['vis_rms']
def fresh_proj(seed=125):
    torch.manual_seed(seed); return Proj100(VIS_RMS).to(DEV)
def save_proj(proj, path):      # the flat format of m104h.py (loadable with m100lib.load_proj100), float32
    torch.save(dict({k: v.detach().float().cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(float(proj.scale))), path + '.tmp'); os.replace(path + '.tmp', path)
