import json, glob, sys, collections, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/lvb_card2_pilot'
rows, vids, train = {}, set(), {}
for f in sorted(glob.glob(f'{D}/p*_*.jsonl')):
    R = []
    for l in open(f):
        try: R.append(json.loads(l))
        except Exception: pass
    vv = {r['video']: r for r in R if r.get('kind') == 'video'}; vids |= set(vv); train.update({v: r['train'] for v, r in vv.items()})
    for r in R:
        if r.get('kind') == 'q' and r['video'] in vv: rows[r['uid']] = r
Q = [r for r in rows.values() if r['answer'] in 'ABCD']
C = ['store', 'store + own LoRA', 'store + shuffled-provenance LoRA', 'store + other-video LoRA', 'store flash reference']
cor = {c: np.array([int(np.argmax(r['res'][c])) == 'ABCD'.index(r['answer']) for r in Q]) for c in C}
V = np.array([r['video'] for r in Q]); uv = sorted(set(V)); idx = {v: np.where(V == v)[0] for v in uv}
rng = np.random.default_rng(0)
def boot(d):
    bs = []
    for _ in range(2000):
        s = rng.choice(uv, len(uv)); ii = np.concatenate([idx[v] for v in s]); bs.append(d[ii].mean())
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
out = dict(n_q=len(Q), n_videos=len(uv), acc={c: round(float(cor[c].mean()), 4) for c in C})
out['sdpa store vs flash reference letter agreement'] = round(float(np.mean([np.argmax(r['res']['store']) == np.argmax(r['res']['store flash reference']) for r in Q])), 4)
for a, b in [('store + own LoRA', 'store'), ('store + own LoRA', 'store + other-video LoRA'), ('store + own LoRA', 'store + shuffled-provenance LoRA'), ('store + other-video LoRA', 'store'), ('store + shuffled-provenance LoRA', 'store')]:
    m, lo, hi = boot(cor[a].astype(float) - cor[b]); out[f'{a} - {b}'] = [round(m, 4), round(lo, 4), round(hi, 4)]
    both = int((cor[a] & cor[b]).sum()); oa = int((cor[a] & ~cor[b]).sum()); ob = int((~cor[a] & cor[b]).sum())
    out[f'flips {a} vs {b}'] = dict(both=both, only_first=oa, only_second=ob, neither=len(Q) - both - oa - ob, share_of_second_correct_kept=round(both / max(1, both + ob), 4))
ms = {}
for c in C[:4]:
    ev = np.array([r['res_mass'][c]['evidence'] for r in Q]); st = np.array([r['res_mass'][c]['store'] for r in Q])
    ok = np.array([r['n_evidence'] > 0 for r in Q]); fr = np.array([r['n_evidence'] / r['n_store'] for r in Q])
    enr = (ev[ok] / np.maximum(st[ok], 1e-9)) / fr[ok]
    ms[c] = dict(evidence_share=round(float(ev.mean()), 4), store_share=round(float(st.mean()), 4), evidence_enrichment_median=round(float(np.median(enr)), 3), evidence_enrichment_mean=round(float(enr.mean()), 3), n_with_evidence=int(ok.sum()))
out['attention'] = ms
T = list(train.values())
out['training'] = dict(n=len(T), held_is_train=sum(t['held_is_train'] for t in T),
    held_base=round(float(np.mean([t['held share, no LoRA'] for t in T])), 5), held_own=round(float(np.mean([t['own held share'] for t in T])), 5),
    held_shuffled=round(float(np.mean([t['shuffled held share'] for t in T])), 5),
    own_gt_base=sum(t['own held share'] > t['held share, no LoRA'] for t in T), own_gt_shuffled=sum(t['own held share'] > t['shuffled held share'] for t in T),
    kl_own_last=round(float(np.mean([t['own kl first/last'][1] for t in T])), 4), sec_mean=round(float(np.mean([t['sec'] for t in T])), 1), peak_GB=max(t['peak GB'] for t in T))
print(json.dumps(out, indent=1))
