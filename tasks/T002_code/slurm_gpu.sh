#!/bin/bash
# Generic single-GPU job for text_embed.py, none_ll.py and train.py. Edit the #SBATCH lines for your cluster; submit from this directory, e.g.
#   sbatch --time=00:20:00 --export=ALL,SCRIPT=text_embed.py,ARGS="--part 0 --nparts 2" slurm_gpu.sh
#   sbatch --time=00:20:00 --export=ALL,SCRIPT=none_ll.py slurm_gpu.sh
#   sbatch --time=08:00:00 --export=ALL,SCRIPT=train.py,ARGS="--name stage1" slurm_gpu.sh      (resumes from state.pt when resubmitted)
# Needs QWEN_PATH (none_ll / train), WEMM_PATH (text_embed), T002_DATA, T002_OUT in the environment (exported before sbatch; --export=ALL).
# train.py / none_ll.py use flash-attention 2 and the flash-linear-attention (fla, Triton) Gated DeltaNet kernels incl. their backward pass.
#SBATCH -J t002gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
set -e
: "${SCRIPT:?set SCRIPT}"; : "${T002_DATA:?set T002_DATA}"; : "${T002_OUT:?set T002_OUT}"
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/${SLURM_JOB_ID:-local}/triton} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYBIN:-python}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"; mkdir -p logs
nvidia-smi --query-gpu=name --format=csv,noheader
echo "START $(date +%s)"
eval "$PY $SCRIPT $ARGS"
echo "END $(date +%s)"
