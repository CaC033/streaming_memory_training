#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH 
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/ctrl_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/ctrl_%A_%a.err
# array index = cond*NPARTS + part ; cond 0 orig, 1 black, 2 swap
CONDS=(orig black swap)
export NPARTS=8
export HISTORY_MODE=blind
export PART=$((SLURM_ARRAY_TASK_ID % NPARTS))
export DONOR_MAP=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/data/donor_map.json
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton MALOW_TRITON_CACHE_ROOT=/tmp/$SLURM_JOB_ID/triton
export FORCE_QWENVL_VIDEO_READER=decord OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/pylib:/data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/MaLoW/src:/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
OUT=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/results/${RUN_TAG:-full}/$HISTORY_MODE/part$PART
test -f $OUT/rank_0_predictions.jsonl && exit 0; mkdir -p $OUT.claim; if [ -f $OUT.claim/jobid ] && [ "$(cat $OUT.claim/jobid)" != "$SLURM_JOB_ID" ] && squeue -h -j $(cat $OUT.claim/jobid) 2>/dev/null | grep -q . ; then exit 0; fi; echo $SLURM_JOB_ID > $OUT.claim/jobid
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/MaLoW
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/run_control.py --model-id /data/gpfs/projects/punim2888/models/Qwen3.5-9B --c2l-checkpoint /data/gpfs/projects/punim2888/models/MaLoW-Qwen3.5-9B \
  --output-dir $OUT --batch-size 1 --dtype bfloat16 --device-map auto --vision-encoder-only --num-frames 766 --max-frames 766 \
  --video-fps 1.0 --video-min-pixels 1024 --video-max-pixels 262144 --video-total-pixels 0 --temperature 0 --system-prompt "" \
  --enable-thinking false --block-lora true --frame-per-lora 2 --base-input-video --base-input-frame-number 2 --base-with-last-2seconds \
  --base-tail-seconds 2.0 --user-defined-scaling 1.0 --tasks ovo_backward --annotation-root /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/data/ovo-annotations \
  --video-root /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/data/ovo_chunked_2fps --no-auto-download-videos --max-new-tokens 128 --num-beams 1 ${LIMIT:+--limit $LIMIT}

