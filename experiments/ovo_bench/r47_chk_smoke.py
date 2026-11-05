"""ovo-47 smoke checks: (1) nseg 0 + original store A seeds: reading a / b / a_stream vs store A original main (lvb_main / lvb_topup);
(2) nseg 0 + ovo-18 seeds (L40S as ovo-18): a vs ovo-18 main, a_rec vs ovo-18 rec, n_text equal; (3) anchors run: totals, timing."""
import json, glob, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
def load(f):
    q = {}; vid = []
    if not os.path.exists(f): return q, vid
    for r in rows(f):
        if r.get('kind') == 'q' and 'logits' in r: q[(r['reading'], r['id'])] = r
        if r.get('kind') == 'video': vid.append(r)
    return q, vid
def cmp(name, new, old):
    ks = [i for i in new if i in old]
    if not ks: print(name, 'no overlap'); return
    same = sum(new[i]['pred'] == old[i]['pred'] for i in ks); md = max(max(abs(a - b) for a, b in zip(new[i]['logits'], old[i]['logits'])) for i in ks)
    print(f'{name}: n {len(ks)} same pred {same} max abs logit diff {md:.4f} correct new/old {sum(new[i]["correct"] for i in ks)}/{sum(old[i]["correct"] for i in ks)}')
SI = json.load(open(B + '/r47_seed_index.json'))
orig = {}
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    if os.path.isfile(f):
        for r in rows(f):
            if r.get('kind') == 'q' and r.get('reading') == 'main' and r.get('video') == '_T2Avd3tFHc':
                if '/lvb_main/' in f and r['id'] in orig: continue
                orig[r['id']] = r
q0, v0 = load(B + '/results/r47_smoke/nseg0_orig.jsonl')
print('(1) nseg0, original seeds; video rows', [{k: r[k] for k in ('chunks', 'sec_per_chunk', 'final_total', 'final_n_anchor_tok', 'mem_GB', 'seed')} for r in v0])
for rd in ('a', 'b', 'a_stream'): cmp(f'  {rd} vs store A original', {i: r for (n, i), r in q0.items() if n == rd}, orig)
s18 = {}
for f in glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('video') == '_T2Avd3tFHc' and r['reading'] in ('main', 'rec'): s18[(r['reading'], r['id'])] = r
qs, vs = load(B + '/results/r47_smoke/nseg0_s18.jsonl')
print('(2) nseg0, ovo-18 seeds; video rows', [{k: r[k] for k in ('chunks', 'sec_per_chunk', 'seed')} for r in vs])
cmp('  a vs ovo-18 main', {i: r for (n, i), r in qs.items() if n == 'a'}, {i: r for (n, i), r in s18.items() if n == 'main'})
cmp('  a_rec vs ovo-18 rec', {i: r for (n, i), r in qs.items() if n == 'a_rec'}, {i: r for (n, i), r in s18.items() if n == 'rec'})
cmp('  b_rec vs ovo-18 rec', {i: r for (n, i), r in qs.items() if n == 'b_rec'}, {i: r for (n, i), r in s18.items() if n == 'rec'})
nt = [(qs[('a_rec', i)]['n_text'], s18[('rec', i)]['n_text']) for (n, i) in qs if n == 'a_rec' and ('rec', i) in s18]
print('  n_text equal', sum(a == b for a, b in nt), 'of', len(nt))
cmp('  (cross-seed) a orig seeds vs a ovo-18 seeds', {i: r for (n, i), r in q0.items() if n == 'a'}, {i: r for (n, i), r in qs.items() if n == 'a'})
qa, va = load(B + '/results/r47_smoke/anc.jsonl')
print('(3) anchors; video rows', [{k: r[k] for k in ('chunks', 'sec_per_chunk', 'final_total', 'final_n_anchor', 'final_n_anchor_tok', 'final_n_vis_store', 'mem_GB')} for r in va])
for rd in ('a', 'b', 'a_rec', 'b_rec', 'a_stream'):
    rr = [r for (n, i), r in qa.items() if n == rd]
    if rr: print(f'  {rd}: n {len(rr)} correct {sum(r["correct"] for r in rr)} n_total {sorted(set(r["n_total"] for r in rr))} n_read {sorted(set(r.get("n_read") for r in rr))[:4]}')
cmp('  b (anchors removed) vs nseg0 a', {i: r for (n, i), r in qa.items() if n == 'b'}, {i: r for (n, i), r in q0.items() if n == 'a'})
cmp('  a vs a_stream (order noise)', {i: r for (n, i), r in qa.items() if n == 'a'}, {i: r for (n, i), r in qa.items() if n == 'a_stream'})
