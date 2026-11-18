"""ovo-145: m126.py (ovo-126) verbatim except the frozen projector = T002 / ovo-135 full-Vript stage-1 projector
(results/r135/returns/T002/stage1/final.pt, 28,923 segments, lam 1.0, final update 7,231) instead of results/r125/B2/final.pt; outputs in results/r145;
eval reads only the new system a145 (old B single-segment rows come from results/r126/eval/a_*.jsonl, not re-run).
Original m126 docstring follows."""
"""ovo-126: LoRA-only single-segment QA training on the frozen ovo-125 B2 projector. Setup = ovo-118 arm L exactly (m118.train('L'), called unchanged
through the snapshot results/r145/m118_snapshot.py: the same 2,221 training questions, 1,000 updates x 16, loss = CE(correct letter | own evidence
segment) + 1.0 * KL(question-only || other video's segment), rank-16 K/V LoRA active only in the segment writes, AdamW lr 1e-4 wd 0.01, warm-up 10,
cosine to 0.1x, clip 1.0, seed 118, projector frozen in eval mode, validation monitor every 100 updates with a checkpoint val_step<N>.pt).
The ONLY change: the frozen projector is results/r135/returns/T002/stage1/final.pt (description + WeMM ranking distillation) instead of results/r104/warm/final.pt.
--mode eval (one job, one read at a time with m118.eval_single = m117 write1 / read1, LoRA on in the writes): system b = ovo-104 final.pt + the
ovo-118 arm L LoRA (results/r118/L/final.pt), re-read here; system a = B2 projector + the new LoRA (results/r145/L/final.pt); a_best = the B2
projector + the checkpoint with the highest validation count, only if that count exceeds the final one by 5 or more. Per system: LVBench 314 and
validation 209 (own evidence at the front, question right after / other video's segment / question only; 4 option orders) and m118.cap_eval
(ovo-104 validation, 400 groups, LoRA on in the write as in ovo-118). The question-only read does not depend on the weights; it is computed once."""
import os, sys, json, shutil, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--steps', type=int, default=1000); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r145'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m118.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r145', '--steps', str(AD.steps)]; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
NODE = os.environ.get('SLURMD_NODENAME', ''); PB2 = f'{B}/results/r135/returns/T002/stage1/final.pt'; P104 = f'{B}/results/r104/warm/final.pt'
def pdiff(p, q): return float(max((a.detach().float() - b.detach().float()).abs().max() for a, b in zip(p.parameters(), q.parameters())))
if AD.mode == 'train':
    TR, STW, info = train_items(); old = PROJ['P1']; PROJ['P1'] = load_proj100(PB2).eval(); ref = load_proj100(PB2).eval()
    CH = dict(job=JOB, node=NODE, gpu=GPU, data=info, projector=PB2, projector_maxdiff_vs_ovo104=pdiff(PROJ['P1'], old), scale_b2=float(PROJ['P1'].scale), scale_ovo104=float(old.scale)); print('CHECK', json.dumps(CH), flush=True)
    proj = train('L', AD.steps, f'{OD}/L', TR, STW); CH['projector_maxdiff_after_training_vs_b2_file'] = pdiff(proj, ref); CH['loraB_absmax'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    torch.save(dict(arm='L', step=AD.steps, lora=LZ.state(), VIS_RMS=float(proj.scale), projector='results/r135/returns/T002/stage1/final.pt'), f'{OD}/L/final.pt'); json.dump(CH, open(f'{OD}/checks_train.json', 'w'), indent=1); print('TRAIN_DONE', json.dumps({k: v for k, v in CH.items() if k != 'data'}), flush=True)
elif AD.mode == 'eval':
    V = {}
    for r in map(json.loads, open(f'{OD}/L/val.jsonl')): V[r['step']] = r
    best = max((s for s in V if s > 0), key=lambda s: (V[s]['own'], s)); SYS = [('a145', PB2, 'results/r145/L/final.pt')]
    if V[best]['own'] - V[AD.steps]['own'] >= 5: SYS.append(('a145_best', PB2, f'results/r145/L/val_step{best}.pt'))
    json.dump(dict(best_step=best, best_own=V[best]['own'], final_own=V[AD.steps]['own'], extra_row=len(SYS) == 2), open(f'{OD}/selected.json', 'w')); NONEC = {}
    with torch.no_grad():
        for name, pp, lp in SYS:
            proj = load_proj100(pp).eval(); lora_reinit(); st = torch.load(f'{B}/{lp}', map_location='cpu', weights_only=False); nt = LZ.load(st['lora']); print('SYSTEM', name, pp, lp, 'step', st['step'], 'lora tensors', nt, flush=True)
            for S_, items in (('lvb', LVBI), ('val', VALI)):
                fo = f'{OD}/eval/{name}_{S_}.jsonl'; t0 = time.time(); out = []
                if os.path.exists(fo): continue
                for it in items:
                    key = (S_, it['id']); LG = eval_single(it, proj, allk=True, none=key not in NONEC)
                    if key not in NONEC: NONEC[key] = {k: v for k, v in LG.items() if k.startswith('none')}
                    else: LG.update(NONEC[key])
                    out.append(qrow(it, LG))
                with open(fo + '.tmp', 'w') as f:
                    for r in out: f.write(json.dumps(r) + '\n')
                    f.write(json.dumps(dict(kind='meta', system=name, set=S_, n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, projector=pp, lora=lp, lora_step=st['step'])) + '\n')
                os.replace(fo + '.tmp', fo); print('EVAL', name, S_, len(out), round(time.time() - t0, 1), flush=True)
            cap_eval(name, proj)
print('ALL_DONE145', flush=True)
