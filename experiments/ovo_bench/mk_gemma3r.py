"""Builds gemma3r.py from gemma2b.py (md5 369d78ba58a5b1845834800b811f26c8) + gemma3r_new.py by asserted replacements. Usage: python mk_gemma3r.py gemma2b.py gemma3r_new.py gemma3r.py"""
import hashlib, sys
s = open(sys.argv[1]).read(); new = open(sys.argv[2]).read(); assert hashlib.md5(s.encode()).hexdigest() == '369d78ba58a5b1845834800b811f26c8'
assert s.startswith('"""')
R = [
 ('import os, sys, json, time, argparse, numpy as np, torch\n', 'import os, sys, json, time, argparse, math, re, numpy as np, torch\n'),
 ("default='results/rg2/lvb20')", "default='results/rg3/lvb20')"),
 ("ap.add_argument('--streams', default='ours,age,shared,first2,mid2')", "ap.add_argument('--streams', default='ours,rand')\nap.add_argument('--extra', type=int, default=0)   # 1 = also gemma2b's hide-one-layer and other-video reads on ours"),
 ("MP = '/data/gpfs/projects/punim2888/models/gemma-4-E4B-it'", "MP = os.environ.get('GEMMA_MODEL', '/data/gpfs/projects/punim2888/models/gemma-4-E4B-it')"),
 ("HIDE = {}   # reader layer", "BIAS = {}   # reader layer -> (first store column, (KV heads, S) values added to the attention logits); set only inside read()\nHIDE = {}   # reader layer"),
 ("    if not new: return None\n",
  "    b = BIAS.get(li)\n    if b is not None:   # per KV head: every query head of that KV head gets the same bias on the store columns\n"
  "        m = m.float().expand(-1, NH, -1, -1).clone(); m[..., b[0]:b[0] + b[1].shape[1]] += b[1].repeat_interleave(NH // b[1].shape[0], 0)[None, :, None, :]; new = True\n"
  "    if not new: return None\n"),
 ("    return C, a, dict(n_evict=nev,", "    C.ochk = ochk; C.otok = otok   # second (= frame index) and stream position of every stored entry, per owning layer (KV heads, S)\n    return C, a, dict(n_evict=nev,"),
 ("def read(C, a, q, orders=None, hide=None):", "def read(C, a, q, orders=None, hide=None, bias=None):"),
 ("C.frozen = True; HIDE.clear()\n", "C.frozen = True; HIDE.clear(); BIAS.clear()\n    if bias: BIAS.update(bias)\n"),
 ("    finally: C.frozen = False; HIDE.clear()\n", "    finally: C.frozen = False; HIDE.clear(); BIAS.clear()\n"),
 ("QALL = [json.loads(l)", new + "QALL = [json.loads(l)"),
 ("gt=q['gt'], realtime=q['realtime'], lg=LG[q['id']])", "gt=q['gt'], realtime=q['realtime'], lg=LG[q['id']], meta=R['META'][q['id']])"),
 ("checks=R['SM'],", "checks=R['SM'], read=R['RI'],"),
 ("load(qs[0]['video'], nF)", "load(vpath(qs[0]['video']), nF)"),
 ("def one(v):\n", "VDIR = os.environ.get('SMT_VIDEO_DIR', '')   # set it when the videos are not at the paths written in the question file\nvpath = lambda p: os.path.join(VDIR, os.path.basename(p)) if VDIR else p\ndef one(v):\n"),
 ("print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False\n", "print('CHECK', json.dumps(SM), flush=True)\n"),
 ("        if not SM['pass']: print('CHECK FAILED, stopping'); sys.exit(1)\n",
  "        SM['read'] = checks_read(F, FID, qs[0]); print('CHECK_READ', json.dumps(SM['read']), flush=True)\n"
  "        if not (SM['pass'] and SM['read']['pass']): print('CHECK FAILED, stopping'); sys.exit(3)   # 3 = failed check, as in the GPU handoff\n        FIRST[0] = False   # only after both checks: an OOM inside them must not leave later videos unchecked\n"),
 ("    LG = {q['id']: {} for q in qs}; ST = {}; R = dict(v=v, qs=qs, LG=LG,", "    LG = {q['id']: {} for q in qs}; META = {q['id']: {} for q in qs}; RI = {}; ST = {}; R = dict(v=v, qs=qs, LG=LG, META=META, RI=RI,"),
 ("        if name == 'ours' and S > 0:\n",
  "        if name in ('ours', 'rand', 'recent'):\n            t2 = time.time(); RI[name] = two_pass(C, a, qs, nF, name, LG, META); sec['two_pass_' + name] = round(time.time() - t2, 1)\n"
  "        if args.extra and name == 'ours' and S > 0:\n"),
 ("R['LG'][qid][f'ours.other@o{k}'] = x", "R['LG'][qid][f'ours.othervid@o{k}'] = x"),   # --extra 1: another VIDEO's store; 'other' is another question's bias here
 ("print('ALL_DONE_GEMMA2', flush=True)", "left = [v for v in mine_v if not os.path.exists(f'{OD}/{v}.jsonl')]\nif left: print('NOT FINISHED', left, flush=True); sys.exit(4)\nprint('ALL_DONE_GEMMA3R', flush=True)"),
]
for a, b in R:
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
s = ('"""gemma3r.py (gemma-3): the PR #14 two-pass read (bayes_kl_gated) on Gemma 4 E4B, on the Later-Use store and on a Random store in the same job.\n'
     'Built by mk_gemma3r.py = gemma2b.py + gemma3r_new.py; streams, stores and plain reads are gemma2b.py unchanged. How to run: tasks/GPU_HANDOFF_2026-12-23.md, Job E.\n'
     'Reads per store (keys <store>@o<k> = plain, <store>.<arm>@o<k>): raw = bias from the question\'s own mid-depth attention; raw_nogate = the same without the KL gate;\n'
     'sub = after projecting out the template-token part; sub_ts = sub + timestamp rule (PR #14 as shipped); other = sub bias of another question of the same video (control).\n'
     'Extra env: GEMMA_MODEL (model folder), SMT_VIDEO_DIR (folder with the videos). The text below is gemma2b.py\'s own description.\n\n') + s[3:]
open(sys.argv[3], 'w').write(s)
