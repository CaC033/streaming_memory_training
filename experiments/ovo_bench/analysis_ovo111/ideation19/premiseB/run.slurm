#!/bin/bash
#SBATCH --job-name=i19pB
#SBATCH --partition=interactive,sapphire,cascade
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseB/job_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseB
export OMP_NUM_THREADS=8
( /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p2_att.py results/r111/lvb r111 > p2_r111.md 2> p2_r111.err; echo rc $? >> p2_r111.err ) &
( /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p2_att.py results/r109/att r109 > p2_r109.md 2> p2_r109.err; echo rc $? >> p2_r109.err ) &
( /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p3_fmt.py > p3_fmt.md 2> p3_fmt.err; echo rc $? >> p3_fmt.err ) &
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p1_proj.py > p1_proj.md 2> p1_proj.err; echo rc $? >> p1_proj.err
wait
echo ALLJOBS_DONE

