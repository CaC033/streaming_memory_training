import json, subprocess
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
V=sorted({json.loads(l)['video'] for l in open(f'{E}/lvb_mcq76.jsonl')}); N=4
for p in range(N):
    a=f'--out results/lvb_textstream/p{p}.jsonl --videos=' + ':'.join(V[p::N])
    print(p, subprocess.run(['sbatch', f'--export=ALL,ARGS={a}', 'txts.slurm'], capture_output=True, text=True).stdout.strip())
