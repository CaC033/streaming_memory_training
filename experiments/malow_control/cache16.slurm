#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/cache_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/logs/cache_%j.err
export X=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control NPROC=15 OMP_NUM_THREADS=1 PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/pylib:/data/gpfs/projects/punim2888/InteractionMEM-TTT/third_party/MaLoW/src
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/malow_control/cache_frames.py

