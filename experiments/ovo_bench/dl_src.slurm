#!/bin/bash
#SBATCH --job-name=ovo_src
#SBATCH --partition=interactive
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/dl_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/dl_%j.err
set -u
D=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data
REV=fec29e3385747b5642d995370143ba92d2819bd2
mkdir -p $D/src_parts && cd $D/src_parts
declare -A SZ=([aa]=10737418240 [ab]=10737418240 [ac]=10737418240 [ad]=10737418240 [ae]=3392071680)
for p in aa ab ac ad ae; do
  f=src_videos.tar.part$p
  for a in 1 2 3 4 5 6 7 8; do
    have=$(stat -c %s $f 2>/dev/null || echo 0)
    [ "$have" = "${SZ[$p]}" ] && break
    echo "$(date '+%F %T') part$p try $a have $have"
    wget -q -c -O $f "https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/resolve/$REV/$f" || sleep 20
  done
  have=$(stat -c %s $f 2>/dev/null || echo 0)
  [ "$have" = "${SZ[$p]}" ] || { echo "SIZE MISMATCH part$p $have"; exit 1; }
  echo "$(date '+%F %T') part$p ok"
done
cd $D
cat src_parts/src_videos.tar.part{aa,ab,ac,ad,ae} | tar -x -f - -C $D && echo "$(date '+%F %T') untar ok" || { echo "UNTAR FAILED"; exit 1; }
rm -f src_parts/src_videos.tar.part* && rmdir src_parts
curl -sL -o $D/ovo_bench_new.json https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/main/data/ovo_bench_new.json
du -sh $D; find $D -name '*.mp4' | wc -l; ls $D
echo DONE
