#!/bin/bash
#SBATCH -A punim2888
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m90_%x_%a_%A.out
# ovo-110 evaluation smoke: the same GPU runs (1) m104e.py without LoRA, (2) m110e.py with B = 0, (3) m110e.py with random B; (2) and (3) compare every read with (1).
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-2B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
CK=results/r107/train_qw/val_step200.pt; OD=results/r110/lvb_smoke_$SLURM_JOB_ID
$PY m104e.py --smoke 99 --ckpt $CK --outdir $OD/ref
$PY m110e.py --smoke 99 --ckpt $CK --outdir $OD/zero --cmp $OD/ref
$PY m110e.py --smoke 99 --ckpt $CK --outdir $OD/rand --lora_rand 0.01 --cmp $OD/ref
echo EVAL_SMOKE_DONE
