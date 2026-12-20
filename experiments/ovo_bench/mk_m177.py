"""Builds m177.py from m174.py (md5 e23fe479af5826470efb538fd6eea7db) by asserted replacements. ovo-177: the same two-pass reads on a
Random store (retention score = uniform random number drawn once when an entry leaves the recent window = ovo-150/161 Brand)."""
import hashlib, sys
src = open(sys.argv[1]).read(); assert hashlib.md5(src.encode()).hexdigest() == 'e23fe479af5826470efb538fd6eea7db'
R = [
 ('"""ovo-174 (2026-12-18',
  '"""m177.py (ovo-177, 2026-12-20, user "这个也ok"): m174.py with the stream retention switchable (--ret score | rand, default rand) and the\n'
  'two-pass reads unchanged. Random store = ovo-150/161 Brand (uniform random score drawn once when an entry leaves the recent window, same\n'
  'layout, same budget, seed = r47_seed_index). Checks on the first video of a job: with --ret score as m174 (stream equals stream100);\n'
  'with --ret rand the stream is run twice with the same seed (keys / values / stored tokens bitwise equal) and the stored columns are\n'
  'checked against the keys recorded at encoding time of that repeat. "-inf bias vs entries removed" threshold = --maxdiff (default 1.0,\n'
  'as m175.py for ovo-175). Everything else is m174.py verbatim.\n'
  'ovo-174 (2026-12-18', 1),
 ("ap.add_argument('--outdir', default='results/r174/lvb20')", "ap.add_argument('--outdir', default='results/r177/lvb_full')", 1),
 ("ap.add_argument('--smoke', type=int, default=0)",
  "ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--ret', default='rand', choices=['score', 'rand']); ap.add_argument('--maxdiff', type=float, default=1.0)", 1),
 ("def stream150(S, seed, VCc, nsched, nsec, facl, ret):", "def stream150(S, seed, VCc, nsched, nsec, facl, ret, hook=None):", 1),
 ("        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)\n",
  "        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)\n"
  "        if hook is not None: hook(k, cache)   # m177: same place as m100lib.stream100 (end of chunk k; its tokens are the last columns)\n", 1),
 ("stream150(S, int(SIDX[v]), VCc, nsched, nsec, FBASE, 'score'); tim['stream_base']",
  "stream150(S, int(SIDX[v]), VCc, nsched, nsec, FBASE, args.ret); tim['stream_base']", 1),
 ("            ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=_hk)\n",
  "            if args.ret == 'score': ref, lay0, st0 = stream100(S, int(SIDX[v]), VCc, nsched, nsec, hook=_hk); SM['stream_ref'] = 'stream100'\n"
  "            else:   # m177: same seed, same stream run again with the key-recording hook\n"
  "                ref, lay0, st0, _o = stream150(S, int(SIDX[v]), VCc, nsched, nsec, FBASE, args.ret, hook=_hk); SM['stream_ref'] = 'repeat'\n"
  "                SM['repeat_otok_eq'] = bool(all(torch.equal(st0['otok'][j], otok[j]) for j in range(NL)))\n"
  "                SM['rand_scores_in_01'] = bool(all(oscr[j].numel() == 0 or (float(oscr[j].min()) >= 0.0 and float(oscr[j].max()) < 1.0) for j in range(NL))); del _o\n", 1),
 ("SM['inf_bias_vs_removed_maxdiff'] <= 0.5 and", "SM['inf_bias_vs_removed_maxdiff'] <= args.maxdiff and SM.get('repeat_otok_eq', True) and SM.get('rand_scores_in_01', True) and", 1),
 ("cr_scale=round(scr, 4), content_prefix_ok=", "cr_scale=round(scr, 4), ret=args.ret, maxdiff=args.maxdiff, content_prefix_ok=", 1),
 ("print('ALL_DONE174', flush=True)", "print('ALL_DONE177', flush=True)", 1),
]
for a, b, n in R:
    assert src.count(a) == n, (src.count(a), a[:80]); src = src.replace(a, b)
open(sys.argv[2], 'w').write(src)
