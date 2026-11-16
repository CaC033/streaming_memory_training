"""ovo-131: the ovo-119 key probe (m119p.py, run unchanged) on the CURRENT write side.
Only change vs ovo-119's probe: projector = results/r125/B2/final.pt (ovo-125) instead of results/r104/warm/final.pt, and the K/V LoRA =
results/r126/L/final.pt (ovo-126) instead of results/r118/L/final.pt. Same training streams / questions / scorers / grids / seed as m119p.py;
code snapshot m118.py is the same file (md5 ec1ca468) as in results/r119 and results/r126. Output: results/r131/probe.json, probe_out.md."""
import os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
S119 = open(f'{HERE}/m119.py').read(); P119 = open(f'{HERE}/m119p.py').read()
OLD = "PROJW = load_ck('results/r118/L/final.pt')"
NEW = ("PROJ['P1'] = load_proj100(f'{B}/results/r125/B2/final.pt').eval(); PROJW = load_ck('results/r126/L/final.pt'); "
       "print('WRITE_SIDE projector B2 scale', float(PROJW.scale), 'proj_maxdiff_vs_B2', float(max((a.detach().float() - b.detach().float()).abs().max() "
       "for a, b in zip(PROJW.parameters(), load_proj100(f'{B}/results/r125/B2/final.pt').parameters()))), flush=True)")
assert S119.count(OLD) == 1; S131 = S119.replace(OLD, NEW)
EX = "exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())"
AR = "sys.argv = ['m119.py', '--mode', 'lib']"
assert P119.count(EX) == 1 and P119.count(AR) == 1, (P119.count(EX), P119.count(AR))
P131 = P119.replace(AR, "sys.argv = ['m119.py', '--mode', 'lib', '--out', 'results/r131']").replace(EX, "exec(compile(S131, f'{HERE}/m119.py', 'exec'), globals())")
print('M131 m119.py md5', hashlib.md5(S119.encode()).hexdigest(), 'm119p.py md5', hashlib.md5(P119.encode()).hexdigest(), flush=True)
__file__ = f'{HERE}/m119p.py'
exec(compile(P131, f'{HERE}/m119p.py', 'exec'), globals())
