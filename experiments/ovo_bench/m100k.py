"""ovo-100 stage 2 clip teacher (Qwen3.5-2B, MEMC_MODEL): for each long_train stream of results/r99/data.json, the raw evidence clip alone
(the evidence NExT-QA video, its two halves in order, 1-s chunks with frames at k+0, k+0.5 s as in the stream) after the stream prompt prefix.
(a) description: prompt '\\n' + DESC + assistant start, greedy decoding up to 160 tokens (stop at <|im_end|>); per generated position the
    teacher's top-64 token ids and log-probs (fp16). (b) questions about the evidence video: all NExT-QA MC questions of that video, except
    any (video, qid) used by a held-out stream (up to 8; the stream's own question first): 5 option scores + the 6 full-attention layer
    outputs at every answer-suffix token (fp16). Output results/r100/clip/<stream>.pt and .json."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--split', default='train'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--outdir', default='results/r100/clip')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
import pandas as pd
DATA = json.load(open(f'{B}/results/r99/data.json')); OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
MC = pd.read_parquet(f'{MS}/data/nextqa/MC/test-00000-of-00001.parquet'); MC['video'] = MC['video'].astype(str)
HELDQ = {(q['video'], int(q['qid'])) for o in DATA if o['split'] == 'heldout' for q in o['questions']}
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
DP = proc.tokenizer.encode('\n' + DESC + post_q, add_special_tokens=False); IMEND = proc.tokenizer.convert_tokens_to_ids('<|im_end|>'); MAXN = 160
todo = [o for o in DATA if o['split'] == args.split]; todo = todo[:1] if args.smoke else todo[args.part::args.nparts]
todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.json")]
def evq(o):
    own = o['questions'][0]; v = own['video']; out = [own]
    for r in MC[MC['video'] == v].itertuples():
        if len(out) >= 8: break
        if int(r.qid) == int(own['qid']) or (v, int(r.qid)) in HELDQ: continue
        out.append(dict(video=v, qid=int(r.qid), type=r.type, question=str(r.question).strip(), options=[str(getattr(r, f'a{j}')) for j in range(5)], gt=int(r.answer), role='evidence_extra'))
    return out
@torch.no_grad()
def one(o, pairs):
    t0 = time.time(); ev = [s for s in o['segs'] if s['role'] == 'evidence']; assert len(ev) == 2 and ev[0]['video'] == ev[1]['video']
    Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1)
    VCc = vision_all(S); vis_rms = float(np.mean([float(VCc[k].float().pow(2).mean(-1).sqrt().mean()) for k in range(nC)]))
    cache = full_encode(S, VCc); del VCc
    st = lin_states(cache); orig = kv_of(cache)
    ids = torch.tensor(DP, device=DEV)[None]; p = (mp + 1 + torch.arange(len(DP), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    out = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=cache, use_cache=True); lgt = model.lm_head(out.last_hidden_state[0, -1]).float()
    gen, tid, tlp = [], [], []; pos = mp + len(DP)
    for t in range(MAXN):
        lp = torch.log_softmax(lgt, -1); v_, i_ = lp.topk(64); tid.append(i_.int().cpu()); tlp.append(v_.half().cpu()); nx = int(lgt.argmax()); gen.append(nx)
        if nx == IMEND: break
        pos += 1; out = lm(inputs_embeds=EMB(torch.tensor([[nx]], device=DEV)), position_ids=torch.full((3, 1, 1), pos, device=DEV), past_key_values=cache, use_cache=True)
        lgt = model.lm_head(out.last_hidden_state[0, -1]).float()
    set_kv(cache, orig); set_lin(cache, st)
    Q = []
    for q in evq(o):
        sid = sid5(q); lg, H = qpass(cache, mp, sid); Q.append(dict(q=q, sid=sid.cpu(), H=H.half().cpu(), lg=lg.cpu()))
    rec = dict(stream=o['stream'], video=ev[0]['video'], ev_chunks=[[s['k0'], s['k1']] for s in ev], nC_clip=nC, vis_rms=vis_rms, gen=gen, tid=torch.stack(tid), tlp=torch.stack(tlp), Q=Q)
    torch.save(rec, f"{OD}/{o['stream']}.pt.tmp"); os.replace(f"{OD}/{o['stream']}.pt.tmp", f"{OD}/{o['stream']}.pt")
    info = dict(stream=o['stream'], video=ev[0]['video'], nC_clip=nC, ntok_gen=len(gen), desc=proc.tokenizer.decode(gen, skip_special_tokens=True), nq=len(Q),
                right=sum(int(x['lg'].argmax()) == x['q']['gt'] for x in Q), vis_rms=vis_rms, sec=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0))
    json.dump(info, open(f"{OD}/{o['stream']}.json", 'w')); print(json.dumps(info)[:600], flush=True)
    del S, cache; torch.cuda.empty_cache()
def dec(o):
    ev = [s for s in o['segs'] if s['role'] == 'evidence']; return decode_stream(dict(segs=ev, nC=sum(s['lb'] - s['la'] for s in ev)))
print('prompt DESC', repr(DESC), 'max new tokens', MAXN, flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(dec, todo[0])} if todo else {}
for j, o in enumerate(todo):
    pairs = fut.pop(j).result()
    if j + 1 < len(todo): fut[j + 1] = EX.submit(dec, todo[j + 1])
    one(o, pairs); del pairs
print('ALL_DONE', flush=True)
