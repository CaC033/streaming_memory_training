"""ovo-49 smoke check: a vs store A original; a_rec vs ovo-18 rec (same seed for _T2Avd3tFHc); a_rec_nh vs ovo-21 notime (cross-run);
n_text per reading; text identity checks."""
import json, glob, os, sys
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
V = sys.argv[2] if len(sys.argv) > 2 else '_T2Avd3tFHc'
F = sys.argv[1] if len(sys.argv) > 1 else B + '/results/r49_smoke/smoke.jsonl'
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
new = {}; vid = []
for r in rows(F):
    if r.get('kind') == 'q' and 'logits' in r: new[(r['reading'], r['id'])] = r
    elif r.get('kind') == 'video': vid.append(r)
print('video rows', [{k: r[k] for k in ('chunks', 'sec_per_chunk', 'sec_stream', 'final_total', 'mem_GB', 'seed', 'gpu')} for r in vid])
def sub(d, rd): return {i: r for (n, i), r in d.items() if n == rd}
def cmp(name, a, b):
    ks = [i for i in a if i in b]
    if not ks: print(name, 'no overlap'); return
    same = sum(a[i]['pred'] == b[i]['pred'] for i in ks); md = max(max(abs(x - y) for x, y in zip(a[i]['logits'], b[i]['logits'])) for i in ks)
    print(f'{name}: n {len(ks)} same pred {same} max abs logit diff {md:.4f} correct {sum(a[i]["correct"] for i in ks)}/{sum(b[i]["correct"] for i in ks)}')
orig = {}
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('reading') == 'main' and r.get('video') == V:
            if '/lvb_main/' in f and r['id'] in orig: continue
            orig[r['id']] = r
s18 = {}
for f in glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('video') == V and r['reading'] in ('main', 'rec'): s18[(r['reading'], r['id'])] = r
r21 = {}
for f in glob.glob(B + '/results/r21/lvb_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('video') == V and r['reading'] in ('main', 'rec', 'notime'): r21[(r['reading'], r['id'])] = r
for rd in ('a', 'a_stream'): cmp(f'{rd} vs store A original', sub(new, rd), orig)
cmp('a vs ovo-18 main', sub(new, 'a'), sub(s18, 'main'))
cmp('a_rec vs ovo-18 rec', sub(new, 'a_rec'), sub(s18, 'rec'))
nt = [(new[('a_rec', i)]['n_text'], s18[('rec', i)]['n_text']) for (n, i) in new if n == 'a_rec' and ('rec', i) in s18]
print('n_text a_rec == ovo-18 rec', sum(x == y for x, y in nt), 'of', len(nt))
cmp('(cross-run) a_rec_nh vs ovo-21 notime', sub(new, 'a_rec_nh'), sub(r21, 'notime'))
cmp('(cross-run) a_rec vs ovo-21 rec', sub(new, 'a_rec'), sub(r21, 'rec'))
nt21 = [(new[('a_rec_nh', i)]['n_text'], r21[('notime', i)].get('n_text')) for (n, i) in new if n == 'a_rec_nh' and ('notime', i) in r21]
print('n_text a_rec_nh == ovo-21 notime', sum(x == y for x, y in nt21), 'of', len(nt21))
for rd in ('a', 'a_rec', 'a_rec_nh', 'a_rec_nt', 'a_rec_tc', 'a_stream'):
    d = sub(new, rd)
    if d: print(f'  {rd}: n {len(d)} correct {sum(r["correct"] for r in d.values())} n_text {sorted(set(r.get("n_text") for r in d.values()))[:3]} n_vt {sorted(set(r.get("n_vt") for r in d.values()))[:3]}')
cmp('a_rec_nt vs a_rec (same stream)', sub(new, 'a_rec_nt'), sub(new, 'a_rec'))
cmp('a_rec_nh vs a_rec (same stream)', sub(new, 'a_rec_nh'), sub(new, 'a_rec'))
