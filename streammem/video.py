"""Mainstream (DeltaS-aligned) input building, ported from experiments/ovo_bench/m38lib.py.
2 fps, two frames per 1-s chunk, frames resized to multiples of 32 px so a chunk has 98-112 visual tokens, chunk timestamps k+0.25 s."""
import json, math, numpy as np, torch
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
from .backbone import proc, build_gpu
from . import paths

TXT0 = 'The following is a video stream, shown in time order.'
def load_questions(qfile=paths.LVB_QFILE):
    """{id: question dict}; fields include video (abs path), video_rel, realtime, question, options, gt, w, h, ev_a, ev_b."""
    return {x['id']: x for x in map(json.loads, open(qfile))}
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # chunks visible at question time t (align 'end')
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{"ABCD"[i]}. {o}' for i, o in enumerate(x['options']))
def dims(w, h, lo=98, hi=112):
    """width, height (multiples of 32) with lo <= tokens <= hi per 2-frame chunk and aspect ratio closest to the source."""
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
class Vid:
    """decoded frames of one video at mainstream size; frames(ks) -> (2*len(ks), H, W, 3). qall = load_questions(...)."""
    def __init__(self, v, qall, all_frames=False, wh=None):
        x0 = next(x for x in qall.values() if x['video_rel'] == v); self.v = v; self.x0 = x0
        self.W, self.H = wh if wh is not None else dims(x0['w'], x0['h']); self.vr = VideoReader(x0['video'], ctx=dcpu(0), width=self.W, height=self.H)
        self.fps = self.vr.get_avg_fps(); self.n = len(self.vr)
        self.nC = max(nvis(x['realtime']) for x in qall.values() if x['video_rel'] == v); self.arr = None
        if all_frames: self.arr = self._get(list(range(self.nC)))
    def _get(self, ks):
        idx = [min(self.n - 1, int(round((k + d) * self.fps))) for k in ks for d in (0.0, 0.5)]
        return np.concatenate([self.vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    def frames(self, ks):
        if self.arr is not None: return np.concatenate([self.arr[2 * k:2 * k + 2] for k in ks], 0)
        return self._get(ks)
def build_inp(frames, ks, nC):
    """processor input for chunks ks (absolute chunk indices, timestamps k+0.25 s); frames = (2*len(ks), H, W, 3). CPU only."""
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * len(ks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in ks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(frames[2 * j:2 * j + 2]) for j in range(len(ks))], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(ks), T=2 * len(ks), ks=list(ks))
def build(frames, ks, nC):
    Bc = build_inp(frames, ks, nC); S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
def qprefix():
    """(pre, post) of the chat template with no video: post is appended after the question."""
    content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); return pre, post
def evchunks(x, nC):
    """chunk indices covering the annotated evidence span [ev_a, ev_b] (LVBench); [] if not annotated."""
    if x.get('ev_a') is None or x.get('ev_b') is None: return []
    a, b = float(x['ev_a']), float(x['ev_b']); e0 = int(math.floor(a))
    evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b)))) if 0 <= k < nC]
    return evk if evk else [min(nC - 1, max(0, e0))]
