import json, subprocess
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
D=json.load(open(f'{E}/lvb76_durations.json'))
V=sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')}); N=10
parts=[[] for _ in range(N)]; load=[0]*N
for v in sorted(V, key=lambda v: -D.get(v, 0)):
    i=load.index(min(load)); parts[i].append(v); load[i]+=D.get(v, 0)
for p in range(N):
    a=f'--out results/lvb_capstate/p{p}.jsonl --videos=' + ':'.join(parts[p])
    print(p, round(load[p]/60), subprocess.run(['sbatch', f'--export=ALL,ARGS={a}', 'capstate.slurm'], capture_output=True, text=True).stdout.strip())
