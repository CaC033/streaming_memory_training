#!/bin/bash
#SBATCH --account=punim2888
#SBATCH --job-name=sal_dl
#SBATCH --partition=sapphire,cascade,interactive
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s/logs/dl_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s/logs/dl_%j.err
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export HF_HUB_ENABLE_HF_TRANSFER=0
hf download tsinghua-ee/video_SALMONN_S --local-dir /data/gpfs/projects/punim2888/InteractionMEM-TTT/models/video_SALMONN_S
hf download tsinghua-ee/ELViM --repo-type dataset --local-dir /data/gpfs/projects/punim2888/InteractionMEM-TTT/data/ELViM --include testdata_elvim.json $(sed 's#^#--include #' /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_salmonn_s/data/elvim_sub20_videos.txt | tr '\n' ' ')
du -sh /data/gpfs/projects/punim2888/InteractionMEM-TTT/models/video_SALMONN_S /data/gpfs/projects/punim2888/InteractionMEM-TTT/data/ELViM
echo DL_DONE
