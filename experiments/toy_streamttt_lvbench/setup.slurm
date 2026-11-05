#!/bin/bash
#SBATCH --job-name=sttt_setup
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/setup_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/setup_%j.err
set -x
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
EXP=$ROOT/experiments/toy_streamttt_lvbench
ENV=/data/gpfs/projects/punim2888/anaconda3/envs/streamttt
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"
export PIP_CACHE_DIR=/data/gpfs/projects/punim2888/.pip_cache
if [ ! -x $ENV/bin/python ]; then conda create -y -p $ENV python=3.12; fi
conda activate $ENV
conda install -y -c conda-forge ffmpeg=6.1
conda install -y -c nvidia cuda-nvcc=12.8
cd $ROOT/third_party/StreamTTT
pip install -r requirements.txt
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.4/causal_conv1d-1.5.4+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install yt-dlp
python -c "import torch, transformers, torchcodec, qwen_vl_utils, flash_attn, causal_conv1d; print('IMPORT_OK', torch.__version__, transformers.__version__)"
echo ENV_DONE
huggingface-cli download zeyun-zhong/StreamTTT-4B --local-dir $ROOT/models/StreamTTT-4B && echo MODEL_DONE
cd $EXP/data
curl -sL -o video_info.meta.jsonl https://huggingface.co/datasets/zai-org/LVBench/resolve/main/video_info.meta.jsonl
mkdir -p videos
for k in aJI8XTa_DII tH_5YbklevQ; do
  yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b" --merge-output-format mp4 -o "videos/${k}.mp4" "https://www.youtube.com/watch?v=${k}" && echo "YT_OK $k" || echo "YT_FAIL $k"
done
ls -la videos
echo SETUP_END

