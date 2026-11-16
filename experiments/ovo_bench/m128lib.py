"""ovo-128 shared code (2026-11-16). Stage 3 of the staged plan: only the 48 per-head gates of the separate-softmax segment read are trained.
Frozen write side = ovo-127's N: projector results/r125/B2/final.pt + K/V LoRA results/r126/L/final.pt (LoRA active only in the segment side
forward). Model parts reused unchanged by import: m106lib (question prompt / qa_read / cache_from / DeltaNet backend switch), m104lib (groups_for,
sec_mean, masked_kv), m110lora (LoRA), m111g (gated read: output = detail-store read + g[layer, head] x separate-softmax section read).
Data = the ovo-111/116 composed VideoMarathon streams (data/vmt/streams_train_askall.json + streams_train_extra.json, paired and ordered exactly
as m116t.py: random.Random(111) shuffle of the pairs); validation = the 20 streams of results/r111/val_pick.json from data/vmt/streams_val2.json.
All questions are asked at the stream end (t_q == nC). Helper functions link / tiles / W_of / by_prop / mcq / decode_comp are copied from m116t.py."""
import os, sys, json, time, math, random, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
LZ.install(lm, FULL, 16, 16.0)
for _p in model.parameters(): _p.requires_grad_(False)
R128 = f'{B}/results/r128'; PJ = 'results/r125/B2/final.pt'; LR = 'results/r126/L/final.pt'
AV = f'{B}/data/vmt/all'; os.makedirs(f'{AV}/v2', exist_ok=True); _m4.VD = AV
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
def link(pc):
    dst = f"{AV}/v2/{pc['stem']}.mp4"
    if not os.path.exists(dst): os.symlink(f"{B}/data/vript/v2/{pc['stem']}.mp4" if pc['source'] == 'Panda-70M' else f"{B}/data/vmt/v2/{pc['stem']}.mp4", dst)
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return torch.from_numpy(np.concatenate([tiles(pc) for pc in s['pieces']])).to(DEV)
def by_prop(Wp, nT): return Wp[torch.clamp((torch.arange(nT, device=DEV).float() * len(Wp) / nT).floor().long(), max=len(Wp) - 1)]
def mcq(x, k=0): n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
rnd = lambda t: [round(float(a), 4) for a in t]
def decode_comp(s):
    for pc in s['pieces']: link(pc)
    return decode_vript(dict(nC=s['nC'], segs=[dict(video=pc['stem'], la=pc['la'], lb=pc['lb']) for pc in s['pieces']]))
def mc_qs(s): return [q for q in s['qs'] if q['fmt'] == 'mc']
def train_pairs(npairs=None):
    """the stream pairs in ovo-116's training order (m116t.py: PAIRS + random.Random(111).shuffle) -> [(stream, partner stream)] flattened a, b, a, b ..."""
    PAIRS = []
    for f in ('data/vmt/streams_train_askall.json', 'data/vmt/streams_train_extra.json'):
        L_ = json.load(open(f'{B}/{f}')); by = {s['target']: s for s in L_}; seen = set()
        for s in L_:
            if s['target'] in seen: continue
            p_ = by[s['partner']]; seen |= {s['target'], p_['target']}; PAIRS.append((s, p_))
    ORDER = list(range(len(PAIRS))); random.Random(111).shuffle(ORDER); out = []
    for i in ORDER[:npairs]: a, b = PAIRS[i]; out += [(a, b), (b, a)]
    return out, len(PAIRS)
def val_streams():
    VS = json.load(open(f'{B}/data/vmt/streams_val2.json')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']
    return [(BYV[t], BYV[BYV[t]['partner']]) for t in PK]
def load_write_side():
    proj = load_proj100(f'{B}/{PJ}'); proj.eval()
    for p_ in proj.parameters(): p_.requires_grad_(False)
    st_ = torch.load(f'{B}/{LR}', map_location='cpu', weights_only=False); n = LZ.load(st_['lora']); assert n == 24, n
    for p_ in LZ.params(): p_.requires_grad_(False)
    return proj, dict(proj=PJ, lora=LR, lora_step=st_.get('step'))
def load_pre(path_or_dict):
    """a precomputed stream -> (record, cache object at the stream end, {'own' / 'other': (section K/V per layer, zero bias per layer)})."""
    d = torch.load(path_or_dict, map_location='cpu', weights_only=False) if isinstance(path_or_dict, str) else path_or_dict
    cache = cache_from(d['END'])
    SEC = {k: ({li: (K.to(DEV), V.to(DEV)) for li, (K, V) in d['SEC'][k].items()}, {li: torch.zeros(d['SEC'][k][li][0].shape[2], device=DEV) for li in FULL}) for k in d['SEC']}
    return d, cache, SEC
def sc_of(cache, mp, x, SE=None): return qa_read(cache, mp, x, *SE)[1] if SE is not None else qa_read(cache, mp, x)[1]
def gate_set(g):
    with torch.no_grad():
        if torch.is_tensor(g): MG.GATE['g'].data.copy_(g.float().to(DEV))
        else: MG.GATE['g'].data.fill_(float(g))
def dedup(rows):
    """one row per question id, as an116.py: the row asked in the stream whose target video is the question's own video if there is one, else the first."""
    by = {}
    for r in rows: by.setdefault(r['id'], []).append(r)
    return [next((r for r in by[i] if r.get('is_target') == 1), by[i][0]) for i in sorted(by)]
