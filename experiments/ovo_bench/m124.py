"""ovo-124: does the current projector already separate near-miss descriptions? No training. Items = results/r124/items.json (m124prep.py): 600
Vript validation segments, each with one OWN sentence of its description and three wrong sentences (n1 another source video; n2 the same source
video, another moment; n3 the other-video segment with the most similar WeMM vector).
Scoring (Qwen frozen; write side as stage 1 / m118.cap_eval): the segment's WeMM vector -> projector -> 8 soft tokens, written one segment at a time
from the prefix state as <|vision_start|> + 8 soft + <|vision_end|> at slot 0 (m117 write1); the description prompt of m104lib (DP) is read from
position QMP + GWS + 1 with only those 10 K/V entries, and the candidate sentence is teacher-forced as the start of the description
(m104lib.desc_ce with the sentence's token ids as target, no <|im_end|>). Score = mean per-token log-likelihood of the sentence.
Per item and weight set: the four sentences read from the OWN segment's entries (own_seg:<kind>); the own sentence read from each wrong
sentence's segment's entries (<kind>_seg:own; the transposed comparison of the stage-1 check); the four sentences with NO segment entries
(none:<kind>, description prompt read from QMP + 1 as m104h.ce_none; independent of the weights, cached per sentence); none_again:own = the own
sentence with no entries recomputed after all other reads of the item (must equal none:own exactly: no state is left behind).
Weight sets: P1 = projector results/r104/warm/final.pt, LoRA off; L = P1 + ovo-118 arm L LoRA (results/r118/L/final.pt, on in the write);
PC = ovo-122 projector + LoRA trained together, 100 % (results/r122/PC_100/final.pt). Uses m118.py as a library (snapshot results/r124)."""
import os, sys, json, shutil, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--wsets', default='P1,L,PC'); ap1.add_argument('--n', type=int, default=0); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r124'; SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m118.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r124']; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
IT = json.load(open(f'{OD}/items.json'))['items']; IT = IT[:AD.n] if AD.n else IT; KS = ('own', 'n1', 'n2', 'n3'); TW = {}; NONE = {}; NODE = os.environ.get('SLURMD_NODENAME', '')
WP = dict(P1=('step0', False), L=('results/r118/L/final.pt', True), PC=('results/r122/PC_100/final.pt', True))
def vec(stream, t):
    if stream not in TW: TW[stream] = np.load(f'{TD4}/{stream}.npz')['tile'].astype(np.float32)
    return TW[stream][t]
def ids(s): return proc.tokenizer.encode(s, add_special_tokens=False)
@torch.no_grad()
def ll(tg, mp, E=None):
    reset(c0); return -float(desc_ce(c0, mp, tg, E, {}) if E is not None else desc_ce(c0, mp, tg))
with torch.no_grad():
    for W_ in AD.wsets.split(','):
        fo = f'{OD}/score_{W_}.jsonl' if not AD.n else f'{OD}/score_{W_}_smoke.jsonl'
        if os.path.exists(fo): continue
        proj = load_ck(WP[W_][0]); lora = WP[W_][1]; t0 = time.time(); done = {json.loads(l)['id'] for l in open(fo + '.tmp')} if os.path.exists(fo + '.tmp') else set(); n = 0
        with open(fo + '.tmp', 'a') as f:
            for it in IT:
                if it['id'] in done: continue
                sg = dict(own=(it['stream'], it['t']), **{k: (it[k]['stream'], it[k]['t']) for k in KS[1:]}); soft = proj(torch.from_numpy(np.stack([vec(*sg[k]) for k in KS])).to(DEV))
                Ek = {k: write1(soft[j], 0, lora) for j, k in enumerate(KS)}; T = {k: ids(it[k]['sent']) for k in KS}; r = dict(kind='q', id=it['id'], w=W_)
                for k in KS: r[f'own_seg:{k}'] = ll(T[k], QMP + GWS, Ek['own'])
                for k in KS[1:]: r[f'{k}_seg:own'] = ll(T['own'], QMP + GWS, Ek[k])
                for k in KS:
                    if it[k]['sent'] not in NONE: NONE[it[k]['sent']] = ll(T[k], QMP)
                    r[f'none:{k}'] = NONE[it[k]['sent']]
                r['none_again:own'] = ll(T['own'], QMP); r['ntok'] = {k: len(T[k]) for k in KS}; f.write(json.dumps(r) + '\n'); f.flush(); n += 1
                if n % 100 == 0: print('Q', W_, n, round(time.time() - t0, 1), flush=True)
            f.write(json.dumps(dict(kind='meta', w=W_, n=len(IT), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, ckpt=WP[W_][0], lora_on=lora, vis_rms=float(proj.scale))) + '\n')
        os.replace(fo + '.tmp', fo); print('SCORED', W_, len(IT), round(time.time() - t0, 1), flush=True)
print('ALL_DONE124', flush=True)
