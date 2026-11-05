import os
from huggingface_hub import snapshot_download
p = snapshot_download('CVML-TueAI/Breakfast-Actions', repo_type='dataset', local_dir='data/breakfast', allow_patterns=['data/*', 'README.md'] + [f'videos/P{i:02d}/cam01/*' for i in range(3, 16)], max_workers=4)
import glob; v = glob.glob('data/breakfast/videos/*/cam01/*.avi'); print('videos', len(v), 'GB %.2f' % (sum(os.path.getsize(x) for x in v) / 1e9))
