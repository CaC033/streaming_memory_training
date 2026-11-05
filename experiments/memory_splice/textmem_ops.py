"""Text-memory pilot, stage A2: memory operations (screenshot Step 2 ADD/MERGE/SUPERSEDE/NOOP; Step 3 BGE-M3 embeddings).
Per video, in time order over described windows: candidates = 3 most recently touched live items + 3 live items most similar (BGE-M3 cosine)
to the new observation; Qwen3.5-9B (text only) picks ADD | MERGE k (+ merged text) | SUPERSEDE k | NOOP. No storage budget here:
every event is logged (with BGE-M3 embeddings) so budgets / eviction policies / in-inference training are replayed offline in stage B.
Videos of one part advance in lockstep, batched. Output: textmem/ops/<video>.jsonl (events) + <video>.npz (embeddings)."""
import os, sys, json, time, argparse, re
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=12)
ap.add_argument('--videos', default=''); ap.add_argument('--maxsteps', type=int, default=0); ap.add_argument('--capdir', default='textmem/cap'); ap.add_argument('--outdir', default='textmem/ops')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
from memc import proc, model, DEV
from transformers import AutoTokenizer, AutoModel
BGE = '/data/gpfs/projects/punim2888/cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181'
btok = AutoTokenizer.from_pretrained(BGE); bge = AutoModel.from_pretrained(BGE, dtype=torch.float16).to(DEV).eval()
def embed(texts):
    out = []
    for i in range(0, len(texts), 128):
        b = btok(texts[i:i + 128], padding=True, truncation=True, max_length=256, return_tensors='pt').to(DEV)
        with torch.no_grad(): h = bge(**b).last_hidden_state[:, 0].float()
        out.append(F.normalize(h, dim=-1).cpu())
    return torch.cat(out).numpy()
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; dur = {}
for x in Q: dur[x['video']] = x['duration']
vs = sorted(dur, key=lambda v: -dur[v]); load = [0.0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in vs:
    j = int(np.argmin(load)); assign[j].append(v); load[j] += dur[v]
vids = assign[args.part] if not args.videos else args.videos.split(',')
OUT = args.outdir; os.makedirs(OUT, exist_ok=True)
proc.tokenizer.padding_side = 'left'
def mmss(t): t = int(t); return f'{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}' if t >= 3600 else f'{t // 60:02d}:{t % 60:02d}'
def obs_text(r): return (r['content'] + (' ' + r['logic'] if r['logic'] else '')).strip()
INSTR = ("You maintain a compact memory of a long video that is being watched.\nExisting memory items:\n{items}\n"
         "New observation ({a}-{b}): {obs}\n\nChoose one operation:\n"
         "ADD - the observation contains new information that is not in memory.\n"
         "MERGE k - the observation continues item k (same people, objects or event) and adds detail; then write the merged item.\n"
         "SUPERSEDE k - the state described in item k has changed; the observation replaces item k.\n"
         "NOOP - the observation adds nothing new.\n"
         "Reply with one line 'Op: ADD', 'Op: MERGE k', 'Op: SUPERSEDE k' or 'Op: NOOP'. "
         "If MERGE, add a second line 'Merged: <at most 50 words combining item k and the observation>'.")
class Mem:
    def __init__(s, v, rows):
        s.v = v; s.obs = [r for r in rows if not r['skip'] and (r['content'] or r['logic'])]; s.i = 0
        s.oemb = embed([obs_text(r) for r in s.obs]) if s.obs else np.zeros((0, 1024), np.float32)
        s.items = {}; s.nid = 0; s.ev = []; s.embs = []   # embs: list of (key, vec)
    def done(s): return s.i >= len(s.obs) or (args.maxsteps and s.i >= args.maxsteps)
    def live(s): return [k for k, it in s.items.items() if it['alive']]
    def cands(s):
        L = s.live()
        if not L: return []
        rec = sorted(L, key=lambda k: -s.items[k]['touched'])[:3]
        rest = [k for k in L if k not in rec]
        if rest:
            sims = np.stack([s.items[k]['emb'] for k in rest]) @ s.oemb[s.i]
            rec += [rest[j] for j in np.argsort(-sims)[:3]]
        return sorted(rec, key=lambda k: s.items[k]['t0'])
    def prompt(s, C):
        o = s.obs[s.i]
        items = '\n'.join(f"[{j + 1}] ({mmss(s.items[k]['t0'])}-{mmss(s.items[k]['t1'])}) {s.items[k]['text']}" for j, k in enumerate(C))
        msg = INSTR.format(items=items, a=mmss(o['t0']), b=mmss(o['t1']), obs=obs_text(o))
        return proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': msg}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    def add(s, text, emb, o, kind):
        k = s.nid; s.nid += 1
        s.items[k] = dict(text=text, emb=emb, t0=o['t0'], t1=o['t1'], alive=True, touched=o['t0'], created=s.i, n_merge=0); return k
    def apply(s, C, reply, merged_emb_fn):
        o = s.obs[s.i]; t = obs_text(o); op, tgt, mtext = 'ADD', None, None
        m = re.search(r'Op:\s*(ADD|MERGE|SUPERSEDE|NOOP)\s*(\d+)?', reply or '', re.I)
        if m:
            op = m.group(1).upper()
            if op in ('MERGE', 'SUPERSEDE'):
                j = int(m.group(2)) - 1 if m.group(2) else -1
                if 0 <= j < len(C): tgt = C[j]
                else: op = 'ADD'
        if op == 'MERGE':
            mm = re.search(r'Merged:\s*(.+)', reply, re.S); mtext = mm.group(1).strip().replace('\n', ' ') if mm else None
            if not mtext: op = 'ADD'
        ev = dict(i=s.i, s=o['s'], t0=o['t0'], t1=o['t1'], obs=t, cands=C, reply=reply, op=op, target=tgt)
        if op == 'ADD':
            ev['new'] = s.add(t, s.oemb[s.i], o, 'add')
        elif op == 'SUPERSEDE':
            s.items[tgt]['alive'] = False; ev['new'] = s.add(t, s.oemb[s.i], o, 'sup'); s.items[ev['new']]['supersedes'] = tgt
        elif op == 'MERGE':
            it = s.items[tgt]; it['text'] = mtext; it['emb'] = merged_emb_fn(mtext); it['t1'] = max(it['t1'], o['t1'])
            it['touched'] = o['t0']; it['n_merge'] += 1; ev['merged'] = mtext; ev['new'] = tgt
        ev['n_live'] = len(s.live()); s.ev.append(ev)
        if 'new' in ev: s.embs.append((len(s.ev) - 1, s.items[ev['new']]['emb'].astype(np.float16)))
        s.i += 1
def gen(prompts, maxnew=80):
    b = proc.tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(DEV)
    with torch.no_grad():
        out = model.generate(**b, max_new_tokens=maxnew, do_sample=False, temperature=None, top_p=None, top_k=None)
    return proc.tokenizer.batch_decode(out[:, b['input_ids'].shape[1]:], skip_special_tokens=True)
mems = []
for v in vids:
    fn = f'{OUT}/{v}.jsonl'
    if os.path.exists(fn): continue
    cf = f'{args.capdir}/{v}.jsonl'; rows = [json.loads(l) for l in open(cf)]
    assert rows[-1].get('END') == 'END', v
    mems.append(Mem(v, rows[:-1]))
print('videos', [m.v for m in mems], 'obs', [len(m.obs) for m in mems], flush=True)
t0 = time.time(); step = 0
while True:
    act = [m for m in mems if not m.done()]
    if not act: break
    need, C = [], {}
    for m in act:
        C[m.v] = m.cands()
        if not C[m.v]: m.apply([], 'Op: ADD', None)          # empty memory -> ADD
        else: need.append(m)
    if need:
        replies = gen([m.prompt(C[m.v]) for m in need])
        mt = [(m, r) for m, r in zip(need, replies)]
        merged = {}
        for m, r in mt:
            mm = re.search(r'Merged:\s*(.+)', r, re.S)
            if mm: merged[m.v] = mm.group(1).strip().replace('\n', ' ')
        me = dict(zip(merged.keys(), embed(list(merged.values())))) if merged else {}
        for m, r in mt: m.apply(C[m.v], r, lambda txt, v=m.v: me[v] if v in me else embed([txt])[0])
    step += 1
    if step % 200 == 0: print('step', step, f'{time.time() - t0:.0f}s', [f'{m.v[:6]}:{m.i}/{len(m.obs)}:{len(m.live())}' for m in act], flush=True)
    for m in [m for m in mems if m.done() and not getattr(m, 'saved', False)]:
        with open(f'{OUT}/{m.v}.jsonl.tmp', 'w') as f:
            for e in m.ev: f.write(json.dumps(e) + '\n')
            fin = {str(k): dict(text=it['text'], t0=it['t0'], t1=it['t1'], alive=it['alive'], n_merge=it['n_merge']) for k, it in m.items.items()}
            f.write(json.dumps(dict(video=m.v, items=fin, n_obs=len(m.obs), END='END')) + '\n')
        np.savez_compressed(f'{OUT}/{m.v}.npz', ev_idx=np.array([e for e, _ in m.embs]), emb=np.stack([x for _, x in m.embs]) if m.embs else np.zeros((0, 1024), np.float16), obs=m.oemb.astype(np.float16))
        os.replace(f'{OUT}/{m.v}.jsonl.tmp', f'{OUT}/{m.v}.jsonl'); m.saved = True
        ops = {}; [ops.__setitem__(e['op'], ops.get(e['op'], 0) + 1) for e in m.ev]
        print('SAVED', m.v, len(m.obs), 'obs', len(m.live()), 'live', ops, f'{time.time() - t0:.0f}s', flush=True)
print('ALL_DONE', flush=True)

