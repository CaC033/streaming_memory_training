#!/bin/bash
#SBATCH --job-name=ovo_vid
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/ovovid_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/ovovid_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
python ovo_extract.py 171,55,48,183,91,115,109,185,113,121,32,151,122,3,105,13,150,95,140,7,252,291,230,206,292,264,233,198,196,282,219,254,242,229,296,255,267,232,274,239 data/ovo_chunked
