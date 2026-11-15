
import json, os
R = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
def show(p, keys=None, n=1800):
    f = f'{R}/{p}'
    if not os.path.exists(f): print('MISSING', p); return
    d = json.load(open(f)); 
    if keys: d = {k: d[k] for k in keys if k in d}
    print('==', p); print(json.dumps(d)[:n])
show('r118/diag_checks.json'); show('r118/gcheck_fp64.json', n=1500); show('r118/vcheck.json', n=1500); show('r118/sens.json', n=2500)
show('r118/smoke_checks.json', ['data', 'step0_vs_m117', 'grad_vs_nograd']); show('r121/checks_D.json'); show('r121/checks_Dft.json'); show('r122/PC_100/checks.json')
show('r118/data_info.json'); show('r119/data_info_G.json'); show('r119/smoke_checks.json', ['ev_only_vs_ovo118_L_final', 'cache_vs_fresh_single_maxabs', 'batched_vs_single_rel', 'gates0_equals_question_only_shifted', 'attn119_vs_m111g_random_gates_maxdiff', 'batched_vs_single_gated_read'])
