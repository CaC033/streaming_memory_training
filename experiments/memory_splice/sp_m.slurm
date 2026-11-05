#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/sp_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/sp_%A_%a.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
NP=${NPARTS:-1}; OUT=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/${TAG:-base}/part$SLURM_ARRAY_TASK_ID.jsonl
test -f $OUT.done && exit 0
mkdir -p $(dirname $OUT); mkdir -p $OUT.claim; if [ -f $OUT.claim/jobid ] && [ "$(cat $OUT.claim/jobid)" != "$SLURM_JOB_ID" ] && squeue -h -j $(cat $OUT.claim/jobid) 2>/dev/null | grep -q . ; then exit 0; fi; echo $SLURM_JOB_ID > $OUT.claim/jobid
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python splice_stream.py --samples data/splice_test.json --videos data/nextqa/NExTVideo --out $OUT --model /data/gpfs/projects/punim2888/models/Qwen3.5-9B \
  --part $SLURM_ARRAY_TASK_ID --nparts $NP --windows ${WINDOWS:-4096,8192} ${LIMIT:+--limit $LIMIT} && grep -q ALL_DONE /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/sp_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out && touch $OUT.done

