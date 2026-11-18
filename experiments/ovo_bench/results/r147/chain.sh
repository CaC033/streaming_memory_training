#!/bin/bash
# submitted once data/vmt/yt147/end.txt exists
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
J0=$(CMD='$PY m147tc.py && $PY m147sel.py' sbatch --parsable --export=ALL -J m147tc m147c.slurm)
DEP=""
for i in 0 1 2 3 4 5 6 7; do
  J=$(M111_SEL=results/r147/data/sel147.json SCRIPT=m147w.py ARGS="--part $i --nparts 8" sbatch --parsable --export=ALL --dependency=afterok:$J0 -J m147w$i m147.slurm); DEP="$DEP:$J"
done
J9=$(CMD='$PY m147streams.py' sbatch --parsable --export=ALL --dependency=afterok$DEP -J m147st --time=00:20:00 -c 4 --mem=16G m147c.slurm)
echo "chain tc=$J0 enc=${DEP#:} streams=$J9"
J10=$(SCRIPT=m148.py ARGS="--mode train" sbatch --parsable --export=ALL --dependency=afterok:$J9 -J m148L m148.slurm)
J11=$(SCRIPT=m148.py ARGS="--mode eval" sbatch --parsable --export=ALL --dependency=afterok:$J10 -J m148e --time=00:40:00 m148.slurm)
J12=$(SCRIPT=m148f.py ARGS="--videos $(cat results/r148/vids_a.txt)" sbatch --parsable --export=ALL --dependency=afterok:$J10 -J m148f_0 m148f.slurm)
J13=$(SCRIPT=m148f.py ARGS="--videos $(cat results/r148/vids_b.txt)" sbatch --parsable --export=ALL --dependency=afterok:$J10 -J m148f_1 m148f.slurm)
echo "ovo-148 train=$J10 eval=$J11 full=$J12,$J13"
