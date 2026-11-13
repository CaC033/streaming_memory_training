# ovo-111 controller (runs in repl): twin arbitration, rolling producers, cache cleanup, validation submission.
import time, json, re
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
P1="gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt"; DL="-p deeplearn --qos=gpgpudeeplearn --constraint='dlg4|dlg5'"
def make(c):
    def cc(cmd, t=120):
        r = c.run_command(cmd, run_timeout_s=t, intent='ovo-111 training'); return r.stdout + r.stderr[-600:]
    def sub(name, args, mem, tm, dep=''):
        d_=f"--dependency={dep}" if dep else ''
        a=cc(f"cd {R}; sbatch --parsable -J {name} -p {P1} --mem={mem} --time={tm} {d_} --export=ALL,SCRIPT=m111t.py,ARGS='{args}' m100t.slurm").strip().split('\n')[-1]
        b=cc(f"cd {R}; sbatch --parsable -J {name}d {DL} --mem={mem} --time={tm} {d_} --export=ALL,SCRIPT=m111t.py,ARGS='{args}' m100t.slurm").strip().split('\n')[-1]
        return [a,b]
    return cc, sub
def step(c, H, NEND=200, AHEAD=28, MINFREE=40, CHUNK=4):
    cc, sub = make(c)
    pairs=[tuple(H['cc'])]+[tuple(p) for p in H['prod'].values()]+[tuple(p) for v in H.get('valN',{}).values() for p in v]
    ids=','.join([x for p in pairs for x in p]+H.get('trainers',[])); o=cc(f"sacct -j {ids} -X -n -o JobID,State%12"); st={}
    for l in o.strip().split('\n'):
        f=l.split()
        if len(f)>=2: st[f[0]]=f[1]
    for a,b in pairs:
        if st.get(a)=='RUNNING' and st.get(b)=='PENDING': cc(f"scancel {b}")
        elif st.get(b)=='RUNNING' and st.get(a)=='PENDING': cc(f"scancel {a}")
    o=cc(f"cd {R}/results/r111; wc -l < train/log.jsonl; df -BG --output=avail /data/gpfs/projects/punim2888 | tail -1; ls train | grep -c '^val_step'; ls train/val_step*.pt; for f in trcache/*.ok; do [ -f \"$f\" ] && python3 -c \"import json,sys; d=json.load(open('$f')); print('OK', d['pos'], d['target'])\"; done 2>/dev/null")
    L=o.split('\n'); U=int(L[0].strip()); free=int(L[1].strip().rstrip('G'))
    oks=[(int(x.split()[1]), x.split()[2]) for x in L if x.startswith('OK ')]
    old=[t for p,t in oks if p < U-1]
    if old: cc(f"cd {R}/results/r111/trcache; rm -f " + ' '.join(f'{t}.pt {t}.ok' for t in old))
    N=H.setdefault('prod_next', 49)
    stale=[x for k,p in H['prod'].items() if int(k.split(':')[1]) <= U+1 for x in p if st.get(x)=='PENDING']
    if stale: cc('scancel ' + ' '.join(stale))
    N=max(N, U+2)
    while N < min(U + AHEAD, NEND) and free > MINFREE:
        b_=min(N+CHUNK, NEND); H['prod'][f'{N}:{b_}']=sub(f'm111p{N}', f'--mode produce --pos {N}:{b_}', '48G', '00:25:00'); N=b_; free -= 5*CHUNK
    H['prod_next']=N
    for x in re.findall(r'val_step(\d+)\.pt', o):
        if x!='0' and x not in H.setdefault('valN',{}):
            H['valN'][x]=[sub(f'm111v{x}_{p}', f'--mode val --ckpt results/r111/train/val_step{x}.pt --tag step{x} --part {p} --nparts 4', '40G', '00:12:00') for p in range(4)]
    # trainer pool: short jobs, no dependency, mutual exclusion by train/lock; keep POOL of them pending or running
    live=[j for j in H.setdefault('trainers',[]) if st.get(j, 'PENDING') in ('PENDING','RUNNING','REQUEUED')]
    k=len(H['trainers'])
    if U >= H.get('STOP', NEND):
        run=[j for j in H['trainers'] if st.get(j) in ('PENDING','RUNNING','REQUEUED')]
        if run: cc('scancel ' + ' '.join(run))
        return st, U, free, len(oks)
    while U < NEND and len(live) < H.get('POOL',5):
        parts = DL if k % 3 == 2 else f"-p {P1}"
        j=cc(f"cd {R}; sbatch --parsable -J m111tq{k} {parts} --mem=64G --time=01:15:00 --export=ALL,SCRIPT=m111t.py,ARGS='--mode train --cache 1 --cache_from 33 --max_min 62' m100t.slurm").strip().split('\n')[-1]
        H['trainers'].append(j); live.append(j); k+=1
    return st, U, free, len(oks)
