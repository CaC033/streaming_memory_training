"""ovo-118: recompute the batched-vs-per-sample gradient cosines in float64. results/r118/gcheck.json printed projector cosines above 1
(1.0040 / 1.0074), which is impossible; suspected cause = float32 accumulation over the ~38M-element flattened projector gradient.
Same batch (batch 500), same seeds, projector in eval mode, as m118.py --mode gcheck. Control: cosine of a gradient with itself in fp32 and fp64.
Uses m118.py as a library (exec with --mode lib; nothing in it runs)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m118.py', '--mode', 'lib']; __file__ = f'{HERE}/m118.py'
exec(compile(open(f'{HERE}/m118.py').read(), f'{HERE}/m118.py', 'exec'), globals())
TR, STW, info = train_items(); order = make_order(len(TR), A.steps, A.bs, A.seed)
def loss_rows(rows, idx, own, oth, non):
    l = 0.0
    for j, r in enumerate(idx):
        n, gt = rows[r]['n'], rows[r]['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1); l = l + (-lo[gt]) + A.wkl * (ln_.exp() * (ln_ - lx)).sum()
    return l
def grads(F, rows, proj, groups):
    for ps in groups.values():
        for p in ps: p.grad = None
    for idx, own, oth, non in F('val', rows, proj): (loss_rows(rows, idx, own, oth, non) / len(rows)).backward()
    return {k: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().cpu() for p in ps]) for k, ps in groups.items()}
def cs(a, b, dt): a = a.to(dt); b = b.to(dt); return float((a * b).sum() / (a.norm() * b.norm()))
OUT = dict(gpu=GPU, job=JOB)
for name, warm in (('step0', 0), ('after_30_batched_updates', 30)):
    proj = copy.deepcopy(PROJ['P1']); lora_reinit(); PP = list(proj.parameters())
    for p in PP: p.requires_grad_(True)
    groups = dict(loraA=[m.A for m in LZ.LORA['mods'].values()], loraB=[m.B for m in LZ.LORA['mods'].values()], proj=PP)
    if warm:
        proj.train(); opt = torch.optim.AdamW([dict(params=PP, lr=A.lr_proj, weight_decay=0.01), dict(params=LZ.params(), lr=A.lr_lora, weight_decay=0.01)])
        for s in range(warm):
            rows = batch(s, TR, STW, order, A.bs)
            for idx, own, oth, non in fwd('val', rows, proj): (loss_rows(rows, idx, own, oth, non) / A.bs).backward()
            torch.nn.utils.clip_grad_norm_(PP + LZ.params(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    proj.eval(); rows = batch(500, TR, STW, order, A.bs); g1 = grads(fwd, rows, proj, groups); g2 = grads(fwd_single, rows, proj, groups)
    OUT[name] = {k: dict(n_elements=int(g1[k].numel()), dtype=str(g1[k].dtype), cos_fp32=cs(g1[k], g2[k], torch.float32), cos_fp64=cs(g1[k], g2[k], torch.float64),
                         self_cos_fp32=cs(g1[k], g1[k], torch.float32), self_cos_fp64=cs(g1[k], g1[k], torch.float64), norm_batched_fp64=float(g1[k].double().norm()), norm_single_fp64=float(g2[k].double().norm())) for k in groups}
    print('G64', name, json.dumps(OUT[name]), flush=True)
json.dump(OUT, open(f'{R18}/gcheck_fp64.json', 'w'), indent=1); print('G64_DONE', flush=True)
