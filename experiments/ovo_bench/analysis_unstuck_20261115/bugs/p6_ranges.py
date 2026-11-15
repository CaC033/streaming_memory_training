
import json, numpy as np
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_unstuck_20261115/bugs'
R = json.load(open(D + '/p6_cpu_model.json')); P3 = R['part3_many_segments']
print('videos', [(r['video'], r['T'], r['groups'], r['max_group']) for r in P3])
vs, ve, sec, qq, rp, ra = [], [], [], [], [], []
for r in P3:
    for sch in ('offline_slots', 'stream_like'):
        x = r[sch]
        for nm in ('merged', 'unmerged'):
            a = x['attention'][f'{nm}:3']; vs.append(a[1]); ve.append(a[3]); sec.append(a[1] + a[2] + a[3]); qq.append(a[4])
        for li in x['stats']:
            s = x['stats'][li]
            if s['merged_over_member_norm_by_slot']: rp += [(sch, v) for v in s['merged_over_member_norm_by_slot']]; ra += [(sch, v) for v in s['aligned_merge_over_member_norm_by_slot']]
f = lambda L: (round(min(L), 3), round(max(L), 3))
print('layer 3, all 3 videos x 2 position schemes x merged/unmerged: vstart', f(vs), 'vend', f(ve), 'section total', f(sec), 'question', f(qq))
for sch in ('offline_slots', 'stream_like'): print(sch, 'merged/member key norm range', f([v for s, v in rp if s == sch]), '| aligned', f([v for s, v in ra if s == sch]), '| max gain from aligning', round(max(b[1] - a[1] for a, b in zip(rp, ra) if a[0] == sch), 4))
for r in P3:
    for sch in ('offline_slots', 'stream_like'):
        a = r[sch]['attention']; print(r['video'], sch, 'layer3 merged: section', round(sum(a['merged:3'][1:4]), 3), 'question', round(a['merged:3'][4], 3), '| unmerged: section', round(sum(a['unmerged:3'][1:4]), 3))
