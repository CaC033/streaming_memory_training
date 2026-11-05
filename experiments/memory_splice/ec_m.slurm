#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=01:00:00
#SBATCH --mem=100G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/ec_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/ec_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
PARTS=${PARTS//:/,}; WINDOWS=${WINDOWS//:/,}
OUT=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/$TAG/part$TAGP.jsonl
test -f $OUT.done && exit 0
mkdir -p $(dirname $OUT); mkdir -p $OUT.claim; if [ -f $OUT.claim/jobid ] && [ "$(cat $OUT.claim/jobid)" != "$SLURM_JOB_ID" ] && squeue -h -j $(cat $OUT.claim/jobid) 2>/dev/null | grep -q . ; then exit 0; fi; echo $SLURM_JOB_ID > $OUT.claim/jobid
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python eval_c.py --out $OUT --parts $PARTS --nparts 30 --ckpt $CKPT $EXTRA && touch $OUT.done

