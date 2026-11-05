import json, subprocess
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
V=sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')})[::3]; N=6
for p in range(N):
    vs=':'.join(V[p::N]); a=f'--out results/lvb_ttt2/p{p}.jsonl --videos={vs}'
    print(subprocess.run(['sbatch', f'--export=ALL,ARGS={a}', 'lvbttt2.slurm'], capture_output=True, text=True).stdout.strip())
