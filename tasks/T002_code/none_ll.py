"""t002 data step 3 (GPU) = m125n.py with paths from arguments / environment (student side, independent of the projector): for every sentence of
<prep>/sents.json the mean per-token log-likelihood under frozen Qwen with NO segment entries: prompt prefix, then the description prompt DP read
from position QMP + 1, the sentence teacher-forced as the start of the description, computed in batches of 64 (sentences sorted by token count)
with the same batched read the training uses (t002lib.ceB). Also re-scores 64 sentences one by one with desc_ce as a check. -> <prep>/none_ll.npy
Environment: QWEN_PATH, T002_DATA, T002_OUT (prep dir = $T002_OUT/prep unless --prep)."""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--prep', default=''); ap.add_argument('--out', default=''); A = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from t002lib import *
OD = A.prep or f"{os.environ['T002_OUT']}/prep"; OUT = A.out or OD; os.makedirs(OUT, exist_ok=True)
SE = json.load(open(f'{OD}/sents.json')); fo = f'{OUT}/none_ll.npy'; t0 = time.time(); out = np.zeros(len(SE), np.float32); order = sorted(range(len(SE)), key=lambda i: SE[i]['n'])
with torch.no_grad():
    for b in range(0, len(order), 64):
        ix = order[b:b + 64]; out[ix] = (-ceB([tid(SE[i]['s']) for i in ix], QMP)).float().cpu().numpy()
        if (b // 64) % 100 == 0: print('N', b, len(order), round(time.time() - t0, 1), flush=True)
    ck = order[::max(1, len(order) // 64)][:64]; ref = []
    for i in ck: reset(c0); ref.append(-float(desc_ce(c0, QMP, tid(SE[i]['s']))))
    reset(c0)
np.save(fo + '.tmp.npy', out); os.replace(fo + '.tmp.npy', fo); d = np.abs(out[ck] - np.array(ref))
print('NONE', json.dumps(dict(n=len(SE), sec=round(time.time() - t0, 1), mean=float(out.mean()), mean_vript=float(np.mean([out[i] for i in range(len(SE)) if SE[i]['kind'] == 'vript'])), mean_vmt=float(np.mean([out[i] for i in range(len(SE)) if SE[i]['kind'] == 'vmt'])),
      batched_vs_one_by_one_maxdiff=float(d.max()), batched_vs_one_by_one_meandiff=float(d.mean()), checked=len(ck), gpu=GPU, job=JOB)), flush=True)
print('ALL_DONE125N', flush=True)
