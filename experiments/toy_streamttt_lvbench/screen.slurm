#!/bin/bash
#SBATCH --partition=deeplearn
#SBATCH --account=punim2888
#SBATCH --qos=gpgpudeeplearn
#SBATCH --constraint=dlg5
#SBATCH --job-name=sttt_screen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/screen_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/screen_%j.err
EXP=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"
conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
export CUDA_HOME=$CONDA_PREFIX TOKENIZERS_PARALLELISM=false STT_ROOT=$ROOT/third_party/StreamTTT
cd $EXP
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p data/videos_2fps results
for f in data/videos/*.mp4; do k=$(basename $f .mp4); o=data/videos_2fps/$k.mp4
  if [ ! -s $o ]; then for enc in "libx264 -preset veryfast -crf 20" "libopenh264 -b:v 2M" "mpeg4 -q:v 3"; do
    ffmpeg -y -loglevel error -i $f -vf "fps=2,scale=-2:480" -an -c:v $enc -threads 8 $o && echo "ENC_OK $enc" && break; done; fi
  ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate -of csv=p=0 $o
done
python toy_run.py --mode screen --ckpt $ROOT/models/StreamTTT-4B --questions data/questions.jsonl \
  --video_dir data/videos_2fps --out results/screen.jsonl
echo SCREEN_END

