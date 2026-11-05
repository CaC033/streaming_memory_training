#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kf_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kf_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
nvidia-smi --query-gpu=name --format=csv,noheader
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python lvb_kfrec.py --videos=gbDR39yIs3Y --evdir results/lvb_ins_cal/rec --out results/lvb_kf_smoke/rec
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python - <<'EOF'
import json
R=json.load(open('results/lvb_kf_smoke/rec/gbDR39yIs3Y.json'))
print({k:R[k] for k in ['n_events','n_merge','write_s','merge_s','decode_s','video_s','video_tok','gen_tok','hit_limit','record_tok','levels','wh']})
for e in R['events'][:3]+R['events'][60:62]: print(e[0],e[1],e[2][:300])
EOF

