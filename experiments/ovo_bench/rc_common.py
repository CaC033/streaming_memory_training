"""Shared helpers for ovo-34 / ovo-35 (no torch import here: the decode pool is forked before CUDA starts)."""
import os, json, re, numpy as np, multiprocessing as mp
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
D = E + '/lvu_oracle_ecbench/data'; VID = D + '/videos_raw'; MARGIN = 5
TMP = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'rc_%s_%d' % (os.environ.get('SLURM_JOB_ID', 'x'), os.getpid()))
def load_mcq():
    return {int(x['uid']): x for x in (json.loads(l) for l in open(D + '/lvb_mcq76.jsonl'))}
def clip_range(x):
    """Same evidence interval as memory_splice/lvb_evonly.py: [a-5, b+5], at least 4 s."""
    dur = x['duration']; a0, b0 = max(0.0, x['a'] - MARGIN), min(dur, x['b'] + MARGIN)
    if b0 - a0 < 4: b0 = min(dur, a0 + 4)
    return a0, b0
def decode(job):
    """job = (key, video, t0, t1, fps, W, H). Frame grid identical to lvb_evonly.build_clip."""
    key, v, t0, t1, fps, W, H = job
    from decord import VideoReader, cpu
    vr = VideoReader(f'{VID}/{v}.mp4', ctx=cpu(0), width=W, height=H, num_threads=2); fps_v = vr.get_avg_fps(); n = len(vr)
    ts = np.arange(t0 + 0.5 / fps, t1, 1.0 / fps); idx = [min(n - 1, int(round(t * fps_v))) for t in ts]
    arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    os.makedirs(TMP, exist_ok=True); p = f'{TMP}/{key}.npy'; np.save(p, arr); del vr
    return key, p, ts.tolist()
class Prefetch:
    """Decode jobs in a forked pool, at most `ahead` pending; yields (key, frames, ts) in job order."""
    def __init__(self, jobs, nw=6, ahead=6):
        self.jobs, self.ahead = jobs, ahead; self.pool = mp.get_context('fork').Pool(nw)
    def __iter__(self):
        pend, i = [], 0
        while i < len(self.jobs) or pend:
            while i < len(self.jobs) and len(pend) < self.ahead:
                pend.append(self.pool.apply_async(decode, (self.jobs[i],))); i += 1
            key, p, ts = pend.pop(0).get(); arr = np.load(p); os.remove(p); yield key, arr, ts
        self.pool.close()
def split_q(q):
    """LVBench question text -> (stem, [option texts]); options are lines '(A) ...'."""
    lines = q.split('\n'); stem, opts = [], []
    for l in lines:
        m = re.match(r'^\(([A-H])\)\s?(.*)$', l)
        if m: opts.append(m.group(2))
        elif opts: opts[-1] += '\n' + l
        else: stem.append(l)
    return '\n'.join(stem), opts
def join_q(stem, opts):
    return stem + '\n' + '\n'.join(f'({"ABCDEFGH"[i]}) {o}' for i, o in enumerate(opts))
WORDS = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
WORDS.update({'once': 1, 'twice': 2, 'thrice': 3})
def parse_num(t):
    m = re.search(r'\d+', t)
    if m: return int(m.group())
    for w in re.findall(r'[a-z]+', t.lower()):
        if w in WORDS: return WORDS[w]
    return None
