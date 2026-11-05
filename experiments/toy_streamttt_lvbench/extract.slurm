#!/bin/bash
#SBATCH --job-name=sttt_vid
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/vid_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench/logs/vid_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/toy_streamttt_lvbench
python3 extract_zip.py '[{"fn": "all_videos/aJI8XTa_DII.mp4", "meth": 8, "cs": 218600916, "us": 220116657, "lho": 39739593730, "crc": 1644864634}, {"fn": "all_videos/tH_5YbklevQ.mp4", "meth": 8, "cs": 927917786, "us": 929007427, "lho": 56904237679, "crc": 1456471454}]' data/videos
ls -la data/videos

