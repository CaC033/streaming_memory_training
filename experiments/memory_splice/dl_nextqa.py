import os, zipfile
from huggingface_hub import hf_hub_download
S = os.environ['S']
for f in ['MC/test-00000-of-00001.parquet', 'videos.zip']:
    p = hf_hub_download('lmms-eval/NExTQA', f, repo_type='dataset', local_dir=f'{S}/data/nextqa'); print('got', p, os.path.getsize(p), flush=True)
z = zipfile.ZipFile(f'{S}/data/nextqa/videos.zip'); names = z.namelist(); print('members', len(names), names[:3], flush=True)
z.extractall(f'{S}/data/nextqa/'); os.remove(f'{S}/data/nextqa/videos.zip'); print('extracted', flush=True)

