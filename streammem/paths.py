"""All filesystem locations in one place. Override with environment variables; defaults are the Spartan layout.

STREAMMEM_ROOT   project root (contains experiments/, data/, models/)
STREAMMEM_MODEL  Qwen3.5-9B checkpoint directory
"""
import os

ROOT = os.environ.get('STREAMMEM_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT')
MODEL = os.environ.get('STREAMMEM_MODEL', '/data/gpfs/projects/punim2888/models/Qwen3.5-9B')
EXP = os.path.join(ROOT, 'experiments')
OVO = os.path.join(EXP, 'ovo_bench')                     # benchmark data/ and results/ live here
LVB_QFILE = os.path.join(OVO, 'data', 'lvb_full_stream.jsonl')   # LVBench 1,549 q in streaming format (ev_a/ev_b evidence)
OVO_QFILE = os.path.join(OVO, 'data', 'ovo_mcq_rtbt.jsonl')      # OVO-Bench real-time + backward 1,468 q
SEED_INDEX = os.path.join(OVO, 'r47_seed_index.json')            # per-video seed index used by ovo-47 onwards
