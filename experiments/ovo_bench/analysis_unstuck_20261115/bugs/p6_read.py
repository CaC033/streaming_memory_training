
import json
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_unstuck_20261115/bugs'
R = json.load(open(D + '/p6_cpu_model.json'))
print('errors:', {k: R[k][-600:] for k in R if k.endswith('_error')})
p1 = R['part1_fp32_vs_bf16']; print('PART 1 fp32 (CPU) vs saved bf16 (GPU), questions', p1['questions'])
for w in ('none', 'own', 'other'): print('  ', w, p1[w])
print('PART 2 slot ablation (32 questions; order-averaged right / original-order right):'); 
for w, v in R['part2_slot_ablation'].items(): print('  ', w, v)
SL = ['vstart', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 'vend']
for li in ('3', '7', '11', '15', '19', '23'):
    s = R['part2_slots'][li]; a = R['part2_attention'][li]
    print(f'layer {li}:'); 
    for k in ('k_norm', 'v_norm', 'k_cos_own_other', 'v_cos_own_other', 'v_rel_own_other', 'k_cos_lora_on_off', 'v_cos_lora_on_off'): print(f'   {k:20s}', [round(x, 3) for x in s[k]])
    print('   attention: prefix %.3f | slots %s | question %.3f  (mean %.1f segments, %.0f question tokens)' % (a['prefix'], [round(x, 3) for x in a['slots']], a['question'], a['mean_ns'], a['mean_question_tokens']))
    print('   mean logit: prefix %.2f | slots %s | question %.2f' % (a['logit_prefix'], [round(x, 2) for x in a['logit_slots']], a['logit_question']))
    print('   key norm: prefix %.2f | slots %s | question %.2f' % (a['kn_prefix'], [round(x, 2) for x in a['kn_slots']], a['kn_question']))
