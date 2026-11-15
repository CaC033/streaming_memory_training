#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH -J unstuck_cpu_probe
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_unstuck_20261115/bugs/p6_cpu_model_%j.out
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_unstuck_20261115/bugs
echo "START $(date +%s) $(hostname)"
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p6_cpu_model.py
echo "END $(date +%s)"
