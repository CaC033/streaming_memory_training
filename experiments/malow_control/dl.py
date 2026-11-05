import os
from huggingface_hub import snapshot_download, hf_hub_download
X = os.environ['X']
p = snapshot_download('zhuomingliu/MaLoW-Qwen3.5-9B', revision='95efc985f3b544121c719aa7876833685b144e53', local_dir='/data/gpfs/projects/punim2888/models/MaLoW-Qwen3.5-9B')
print('ckpt', p, os.listdir(p), flush=True)
for sp in ['backward', 'realtime', 'forward']:
    hf_hub_download('kcz358/OVOBench', f'{sp}/test-00000-of-00001.parquet', repo_type='dataset', local_dir=f'{X}/data/ovo-annotations')
print('ann done', flush=True)
import json
from huggingface_hub import HfApi
info = HfApi().model_info('Qwen/Qwen3.5-9B', revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a', files_metadata=True)
print('base files', json.dumps({s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(('.safetensors', '.json'))}), flush=True)

