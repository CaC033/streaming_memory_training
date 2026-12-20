"""Builds m175.py from m174.py (md5 e23fe479af5826470efb538fd6eea7db): one check threshold 0.5 -> 1.0 (ovo-175 part 1, user 2026-12-20)."""
import hashlib, sys
s = open(sys.argv[1]).read(); assert hashlib.md5(s.encode()).hexdigest() == 'e23fe479af5826470efb538fd6eea7db'
old = "SM['inf_bias_vs_removed_maxdiff'] <= 0.5 and"; assert s.count(old) == 1 and s.startswith('"""')
t = s.replace(old, "SM['inf_bias_vs_removed_maxdiff'] <= 1.0 and")
t = '"""m175.py = m174.py (ovo-174, md5 e23fe479af5826470efb538fd6eea7db) with ONE change (ovo-175, user 2026-12-20 "ok"): the check\n"-inf bias vs entries removed" allows a max logit difference of 1.0 instead of 0.5 (part 1 first video: 0.875, same answer 18/18).\n' + t[3:]
open(sys.argv[2], 'w').write(t)
