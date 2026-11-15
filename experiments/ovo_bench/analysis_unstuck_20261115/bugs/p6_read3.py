
import json, numpy as np
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_unstuck_20261115/bugs'
R = json.load(open(D + '/p6_cpu_model.json')); print('total_sec', R.get('total_sec'), 'errors', [k for k in R if k.endswith('_error')])
for row in R.get('part3_many_segments', []):
    print(f"video {row['video']}: T {row['T']} segments, {row['groups']} groups, largest group {row['max_group']}, {row['sec']} s")
    for sch in ('offline_slots', 'stream_like'):
        x = row[sch]; print(f"  [{sch}] positions {x['first_pos']}..{x['last_pos']}, question after position {x['mp']}, {x['questions']} questions")
        for li in ('3', '11', '19'):
            s = x['stats'][li]
            print(f"    layer {li}: merged/member key norm by slot {s['merged_over_member_norm_by_slot']}"); print(f"              aligned-merge/member          {s['aligned_merge_over_member_norm_by_slot']}")
            print(f"              key cos adjacent segments     {s['key_cos_between_segments_by_slot']}"); print(f"              value cos adjacent segments   {s['value_cos_between_segments_by_slot']}")
        for nm in ('merged', 'unmerged'):
            for li in ('3', '7', '11', '15', '19', '23'):
                a = x['attention'][f'{nm}:{li}']; print(f"    attention {nm:8s} layer {li:>2s}: prefix {a[0]:.3f} | vstart {a[1]:.3f} soft8 {a[2]:.3f} vend {a[3]:.3f} | question {a[4]:.3f} || mean logit prefix {a[5]:.2f} vstart {a[6]:.2f} soft {a[7]:.2f} vend {a[8]:.2f} question {a[9]:.2f}")
