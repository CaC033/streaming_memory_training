
s = open('ovo_stream18.py').read()
old = "math.ceil((b_ - a_) * args.kpps - 1e-9)))\n"; assert s.count(old) == 1
s = s.replace(old, "math.ceil((b_ - a_) * args.kpps - 1e-9))); nm_ = min(nm_, max(1, int(b_ - a_)))   # no duplicate pairs on very short events\n")
open('ovo_stream18.py', 'w').write(s); print('ok')

