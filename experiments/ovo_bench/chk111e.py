"""ovo-111 smoke of m111e.py (LVBench evaluation with the gated read), both passes in one job on one card:
(1) val_step0 (g = 0, B = 0): every section read equals the carved read without a section, bitwise; stream unchanged by the side writes;
(2) g ~ N(0, 0.1), B ~ N(0, 0.01), compared with (1): reads without a section (base, carved_none, masked_none, qonly) bitwise equal, section reads changed."""
import subprocess, sys, shutil, os
PY = sys.executable; B = 'results/r111'
for d in ('lvb_smoke_g0', 'lvb_smoke_rand'): shutil.rmtree(f'{B}/{d}', ignore_errors=True)
r = subprocess.run([PY, 'm111e.py', '--smoke', '4', '--ckpt', 'results/r111/train/val_step0.pt', '--outdir', f'{B}/lvb_smoke_g0']); print('pass1 exit', r.returncode, flush=True)
if r.returncode: sys.exit(r.returncode)
r = subprocess.run([PY, 'm111e.py', '--smoke', '4', '--ckpt', 'results/r111/train/val_step0.pt', '--gate_rand', '0.1', '--lora_rand', '0.01', '--cmp', f'{B}/lvb_smoke_g0', '--outdir', f'{B}/lvb_smoke_rand']); print('pass2 exit', r.returncode, flush=True)
sys.exit(r.returncode)
