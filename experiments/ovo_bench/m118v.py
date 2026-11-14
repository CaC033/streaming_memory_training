"""ovo-118: why does the in-training step-0 validation (own 76 / other 65 / question-only 118, jobs 35083190 and 35083191) differ from the
evaluation job's original-order counts on the same 209 questions (75 / 65 / 116, results/r118/eval/step0_val.jsonl)? Same weights (ovo-104
projector, LoRA B = 0). One process: (a1) validation-style pass (order 0 only) before anything else; (a2) the same after train_items();
(b) evaluation-style pass (all orders); (v) the real validate() after the exact set-up train() does for arm L. Each compared per question with
the stored evaluation rows; counts computed both as validate() does and as an118.right() does. Uses m118.py as a library (--mode lib)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m118.py', '--mode', 'lib']; __file__ = f'{HERE}/m118.py'
exec(compile(open(f'{HERE}/m118.py').read(), f'{HERE}/m118.py', 'exec'), globals())
REF = {r['id']: r for r in map(json.loads, open(f'{R18}/eval/step0_val.jsonl')) if r['kind'] == 'q'}; GT = {it['id']: it['gt'] for it in VALI}; OUT = dict(gpu=GPU, job=JOB, n=len(VALI), ids_same_as_ref=sorted(REF) == sorted(GT), gt_same_as_ref=all(int(GT[i]) == REF[i]['gt'] for i in GT))
W3 = ('none@o0', 'own@o0', 'other@o0')
def cnt(D): return {w: sum(int(int(np.argmax(D[i][w])) == GT[i]) for i in GT) for w in W3}
def cmp(Da, Db):
    o = {}
    for w in W3:
        dif = [i for i in GT if int(np.argmax(Da[i][w])) != int(np.argmax(Db[i][w]))]; o[w] = dict(max_diff=max(max(abs(p - q) for p, q in zip(Da[i][w], Db[i][w])) for i in GT), identical=sum(int(Da[i][w] == Db[i][w]) for i in GT), choice_differs=len(dif),
                    examples=[dict(id=i, gt=int(GT[i]), a=Da[i][w], b=Db[i][w]) for i in dif[:4]])
    return o
RL = {i: REF[i]['lg'] for i in GT}; OUT['count_ref_as_validate'] = cnt(RL)
P1 = load_ck('step0'); a1 = {it['id']: eval_single(it, P1, allk=False, none=True) for it in VALI}; OUT['count_a1'] = cnt(a1); OUT['a1_vs_ref'] = cmp(a1, RL); print('V a1', json.dumps(OUT['count_a1']), json.dumps(OUT['count_ref_as_validate']), flush=True)
TR, STW, info = train_items(); a2 = {it['id']: eval_single(it, P1, allk=False, none=True) for it in VALI}; OUT['count_a2_after_train_items'] = cnt(a2); OUT['a2_vs_a1'] = cmp(a2, a1)
b = {it['id']: eval_single(it, P1) for it in VALI}; OUT['count_b_all_orders'] = cnt(b); OUT['b_vs_ref'] = cmp(b, RL); OUT['b_vs_a1'] = cmp(b, a1)
proj = copy.deepcopy(PROJ['P1']); lora_reinit()
for p in proj.parameters(): p.requires_grad_(False)
proj.train(False); opt = torch.optim.AdamW([dict(params=LZ.params(), lr=A.lr_lora, weight_decay=0.01)]); NONE0.clear(); OUT['validate_fn'] = validate(0, proj, None)
a3 = {it['id']: eval_single(it, proj, allk=False, none=True) for it in VALI}; OUT['count_a3_train_setup'] = cnt(a3); OUT['a3_vs_a1'] = cmp(a3, a1)
json.dump(OUT, open(f'{R18}/vcheck.json', 'w'), indent=1); print('VCHECK', json.dumps({k: v for k, v in OUT.items() if k.startswith('count') or k in ('validate_fn', 'ids_same_as_ref', 'gt_same_as_ref')}), flush=True)
for k in ('a1_vs_ref', 'a2_vs_a1', 'b_vs_ref', 'b_vs_a1', 'a3_vs_a1'): print('VCMP', k, json.dumps({w: {q: v for q, v in OUT[k][w].items() if q != 'examples'} for w in W3}), flush=True)
print('VEX', json.dumps(OUT['a1_vs_ref']['none@o0']['examples'])[:1500], flush=True); print('V_DONE', flush=True)
