"""ovo-111 smoke check 4 (+ check 5: 2 updates at gate lr 1e-2) on one card: stage-0b script (m111b.py) and the training code's deletion (m111t.py --checks 4) on the same stream in one job."""
import subprocess, sys, os
PY = sys.executable; T = 'v_nKn2uQTVo-U'
r = subprocess.run([PY, 'm111b.py', '--only', T, '--budgets', '2048', '--out', 'results/r111/chk4'], check=False); print('m111b exit', r.returncode, flush=True)
if r.returncode: sys.exit(r.returncode)
r = subprocess.run([PY, 'm111t.py', '--mode', 'smoke', '--checks', '4', '--out', 'results/r111/smoke', '--s0b', 'results/r111/chk4', '--strict4', '1', '--smoke_stream', T], check=False); print('m111t exit', r.returncode, flush=True)
if r.returncode: sys.exit(r.returncode)
r = subprocess.run([PY, 'm111t.py', '--mode', 'smoke', '--checks', '5', '--out', 'results/r111/smoke'], check=False); print('m111t check5 exit', r.returncode, flush=True); sys.exit(r.returncode)
