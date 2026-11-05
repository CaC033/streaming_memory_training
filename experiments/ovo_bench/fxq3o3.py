
s = open('ovo_stream_q3o.py').read()
old = "assert args.cond == 'store' and args.score == 'use' and args.buckets == 0 and not args.nogroup, 'ovo_stream7 runs on store A only'"
assert s.count(old) == 1
s = s.replace(old, "assert args.cond in ('store', 'window', 'full', 'random') and args.score == 'use' and args.buckets == 0 and not args.nogroup, 'q3o: store A or window / full / random references'")
open('ovo_stream_q3o.py', 'w').write(s); print('ok')

