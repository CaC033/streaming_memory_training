#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p cascade,sapphire
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r29_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r29_%j.err
# usage (from ovo_bench/): sbatch --export=ALL,STEP=<extract|kmeans|analyze|all>,VIDS="<v ...>" r29_cpu.slurm
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
if [ "$STEP" = extract ] || [ "$STEP" = all ]; then $PY extract_r29.py $VIDS || exit 1; fi
if [ "$STEP" = kmeans ] || [ "$STEP" = all ]; then $PY kmeans_r30.py || exit 1; fi
if [ "$STEP" = analyze ] || [ "$STEP" = all ]; then $PY analyze_r29.py && $PY analyze_r30.py && $PY analyze_r32.py; fi
echo JOB_DONE

