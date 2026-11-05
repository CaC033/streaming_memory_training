#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s4345_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s4345_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/r43_smoke results/r45_smoke
$PY - <<'P'
import numpy as np, json, torch, torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
EB='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench'; v='1FsiZgGZU70'; c=np.load(f'{EB}/data/frames1fps/{v}.npy',mmap_mode='r'); secs=list(range(600,620))
d=VideoDecoder(f'{EB}/data/videos_raw/{v}.mp4'); m=d.metadata; dur=json.load(open(f'{EB}/data/frames1fps/{v}.json'))['duration']; W=448; h=int(round(m.height*W/m.width/2)*2)
fr=d.get_frames_played_at(seconds=[min(t+0.5,dur-0.05) for t in secs]).data
fr=F.interpolate(fr.float(),size=(h,W),mode='bilinear',antialias=True,align_corners=False).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).numpy()
x=c[secs].astype(int); print('DECODE_CHECK shape', fr.shape, x.shape, 'mean abs diff', np.abs(fr.astype(int)-x).mean(), 'exact frac', (fr==c[secs]).mean())
P
$PY dup45.py --smoke 3 --out results/r45_smoke/s.jsonl
$PY feat43.py --qsel data/qsel43.json --smoke 2 --out results/r43_smoke/s.jsonl
