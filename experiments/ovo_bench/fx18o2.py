
s = open('ovo_stream18o.py').read()
for old, new in [("assert set(vids) <= set(ALLV), 'videos without captions'", "assert args.no_caps or set(vids) <= set(ALLV), 'videos without captions'"),
                 ("if 'smoke' not in OUT: assert n_ev > 0, 'no ev_a/ev_b in qfile'", "if 'smoke' not in OUT and not args.no_caps: assert n_ev > 0, 'no ev_a/ev_b in qfile'")]:
    assert s.count(old) == 1, old; s = s.replace(old, new)
open('ovo_stream18o.py', 'w').write(s); print('ok')

