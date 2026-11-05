import json, glob, subprocess
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
V = '_T2Avd3tFHc'
def load(files, reading, key='reading'):
    d = {}
    for f in files:
        out = subprocess.run(['grep', '-h', V, f], capture_output=True, text=True).stdout
        for l in out.splitlines():
            try: r = json.loads(l)
            except Exception: continue
            if r.get('kind') == 'q' and r.get(key) == reading and r.get('video') == V: d[r['id']] = r
    return d
S = {'r46_smoke_nseg0_a': load([B + '/results/r46_smoke/nseg0.jsonl'], 'a'),
     'r47_A_orig_a': load([B + '/results/r47_smoke/nseg0_orig.jsonl'], 'a'),
     'r47_B_s18_a': load([B + '/results/r47_smoke/nseg0_s18.jsonl'], 'a'),
     'rep1': load([B + '/results/r47_smoke/rep1.jsonl'], 'a'), 'rep2': load([B + '/results/r47_smoke/rep2.jsonl'], 'a'),
     'r47_anc_b': load([B + '/results/r47_smoke/anc.jsonl'], 'b'),
     'storeA_topup': load(glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'), 'main'),
     'storeA_main': load(glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl'), 'main'),
     's18_main': load(glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'), 'main'),
     'r46_b': load(glob.glob(B + '/results/r46/p*.jsonl'), 'b')}
for k, d in S.items(): print(k, len(d), 'seed', sorted(set(r.get('seed') for r in d.values())), 'store_fp', sorted(set(r.get('store_fp') for r in d.values()))[:2])
ks = list(S)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        a, b = S[ks[i]], S[ks[j]]; c = [q for q in a if q in b]
        if not c: continue
        md = max(max(abs(x - y) for x, y in zip(a[q]['logits'], b[q]['logits'])) for q in c)
        print(f'{ks[i]} vs {ks[j]}: n {len(c)} same pred {sum(a[q]["pred"] == b[q]["pred"] for q in c)} maxdiff {md:.3f}')
