#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/base_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/base_%A_%a.err
export NPARTS=8 PART=$SLURM_ARRAY_TASK_ID HISTORY_MODE=orig
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton MALOW_TRITON_CACHE_ROOT=/tmp/$SLURM_JOB_ID/triton
export FORCE_QWENVL_VIDEO_READER=decord OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/pylib:/data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/MaLoW/src:/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
OUT=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/results/full/base_text/part$PART
test -f $OUT/rank_0_predictions.jsonl && exit 0; mkdir -p $OUT.claim; if [ -f $OUT.claim/jobid ] && [ "$(cat $OUT.claim/jobid)" != "$SLURM_JOB_ID" ] && squeue -h -j $(cat $OUT.claim/jobid) 2>/dev/null | grep -q . ; then exit 0; fi; echo $SLURM_JOB_ID > $OUT.claim/jobid
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/MaLoW
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/run_control.py --model-id /data/gpfs/projects/punim2888/models/Qwen3.5-9B --output-dir $OUT --batch-size 1 --dtype bfloat16 --device-map auto \
  --video-fps 1.0 --video-min-pixels 1024 --video-max-pixels 262144 --video-total-pixels 0 --temperature 0 --system-prompt "" \
  --enable-thinking false --no-video --tasks ovo_backward --annotation-root /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/data/ovo-annotations \
  --no-auto-download-videos --max-new-tokens 128 --num-beams 1

