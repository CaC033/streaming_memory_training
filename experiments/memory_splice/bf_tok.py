
import os, json, argparse, glob, numpy as np, torch, torch.nn.functional as F, pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata
from decord import VideoReader, cpu
ap = argparse.ArgumentParser(); ap.add_argument('--parts', default='P03'); args = ap.parse_args()
OUT = 'results/bf_tok'; os.makedirs(OUT, exist_ok=True)
M = '/data/gpfs/projects/punim2888/models/Qwen3.5-9B'
BF = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/breakfast'
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
VTOK = model.config.video_token_id; LAYERS = [0, 16]; CHUNKS = [16, 8, 4]
ann = pd.concat([pd.read_parquet(f) for f in glob.glob(BF + '/data/*.parquet')]); ann = ann[ann.camera == 'cam01'].drop_duplicates('video_path')
LAB = {os.path.basename(r['video_path']).replace('.avi', ''): list(r['labels']) for _, r in ann.iterrows()}
# token mean for centring: from NExT-QA segment means (different dataset, no leakage)
nx = np.concatenate([np.load(f)['emb'] for f in sorted(glob.glob('results/segemb/c16_part*.npz'))]).astype(np.float32)
lay_all = list(np.load(sorted(glob.glob('results/segemb/c16_part*.npz'))[0])['layers'])
MU = {L: torch.tensor(nx[:, lay_all.index(L)].mean(0), device='cuda') for L in LAYERS}
tmpl = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}]}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
for P in args.parts.split(':'):
    paths = sorted(glob.glob(f'{BF}/videos/{P}/cam01/*.avi'))
    if all(os.path.exists(f'{OUT}/{P}_c{C}.npz') for C in CHUNKS): continue
    store = {C: dict(tok={L: [] for L in LAYERS}, video=[], seg=[], cover=[]) for C in CHUNKS}
    for p in paths:
        v = os.path.basename(p).replace('.avi', ''); vr = VideoReader(p, ctx=cpu(0)); fps = vr.get_avg_fps(); n = len(vr)
        secs = np.arange(0.5, n / fps, 1.0); idx = [min(n - 1, int(round(x * fps))) for x in secs]
        arr = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2).float()
        arr = F.interpolate(arr, size=(240, 320), mode='bilinear', antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy(); T = len(arr)
        for C in CHUNKS:
            for k, c0 in enumerate(range(0, T, C)):
                c = list(range(c0, min(c0 + C, T))); c = c[:len(c) - len(c) % 2]
                if len(c) < max(2, C // 2): continue
                mv = VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord')
                inp = proc(text=[tmpl], videos=[np.ascontiguousarray(arr[c])], video_metadata=[mv], do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt').to('cuda')
                with torch.no_grad(): o = model.model(**inp, output_hidden_states=True, use_cache=False)
                m = inp['input_ids'][0] == VTOK
                for L in LAYERS:
                    x = o.hidden_states[L][0][m].float() - MU[L]; store[C]['tok'][L].append(F.normalize(x, dim=-1).half())
                t0s, t1s = c[0] * fps, (c[-1] + 1) * fps; cov = {}
                for a in LAB.get(v, []):
                    ov = max(0, min(a['end'], t1s) - max(a['start'], t0s))
                    if ov > 0: cov[a['label']] = cov.get(a['label'], 0) + ov
                store[C]['video'].append(v); store[C]['seg'].append(k); store[C]['cover'].append(json.dumps(cov))
    for C in CHUNKS:
        st = store[C]; N = len(st['video']); res = {}
        for L in LAYERS:
            toks = st['tok'][L]; nt = max(t.shape[0] for t in toks)
            # cov[a, b, j] = max cosine of token j of segment b against all tokens of segment a ; mean token per segment kept too
            cv = np.zeros((N, N, nt), np.float16)
            for a in range(N):
                for b in range(N):
                    if a != b: cv[a, b, :toks[b].shape[0]] = (toks[b] @ toks[a].T).max(1).values.float().cpu().numpy()
            res[f'cov_L{L}'] = cv
            res[f'mean_L{L}'] = torch.stack([F.normalize(t.float().mean(0), dim=0) for t in toks]).cpu().numpy()
        np.savez(f'{OUT}/{P}_c{C}.npz', ntok=np.array([t.shape[0] for t in st['tok'][LAYERS[0]]]), video=np.array(st['video']), seg=np.array(st['seg']), cover=np.array(st['cover']), **res)
        print(P, C, 'segments', N, flush=True)
