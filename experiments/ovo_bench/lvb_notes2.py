"""lvb_notes2.py = lvb_notes.py (ovo-11) + --capdir (caption folder) + --records (which generated records to build; a record not built is empty).
"""
"""ovo-11 text-only premise test: three ways of writing a bounded semantic record from the same high-res self-captions
(memory_splice/results/lvb_cap_hr, 16-s slices, each described alone), compared at the same record budget B tokens (default 2048).
Every record is built causally over the video's captions in time order, never sees a question, and stays <= B tokens at all times.
  uni     independent 16-s captions, uniform in time: keep captions whose index % stride == 0; stride doubles whenever over B
  unifill online: stride skeleton + a recent tail; over B drops the oldest off-skeleton caption, doubles stride only when none left
  recent  independent 16-s captions, most recent ones that fit in B (FIFO)
  multi   budget-triggered multi-scale merging: each caption enters as a level-0 item; while over B, the oldest run of 4 consecutive
          items of the same level (excluding the newest 4 items) is merged by the model into one item of the next level
  notes   running notes written with the previous notes visible: every 4 captions (64 s) the model reads the current notes + the new
          captions and writes operation lines (NEW entity / SEEN entity / EVENT); the program applies them (ids, first/last time and
          seen counts are kept by the program, never by the model). Over B: timeline lines merged with the same rule as multi
          (timeline share > 60%), otherwise the least-seen, oldest entity is dropped.
Answering (phase answer): frozen Qwen3.5-9B, text only, same prompt and letter scoring as lvb_captext.py; conditions q_only, uni, recent,
unifill, multi, notes, plus multi_other / notes_other (record of the next video in sorted order: content placebo, multi/notes only).
Phase build writes results/lvb_notes/rec/<video>.json (records, all generations, timings); phase answer writes results/lvb_notes/p{part}.jsonl.
"""
import os, sys, json, re, time, argparse
import torch
ap = argparse.ArgumentParser()
ap.add_argument('--phase', default='build'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--videos', default=''); ap.add_argument('--B', type=int, default=2048); ap.add_argument('--out', default='results/lvb_notes')
ap.add_argument('--capdir', default='lvb_cap_hr', help='caption folder under memory_splice/results'); ap.add_argument('--records', default='multi,notes', help='generated records to build')
ap.add_argument('--mb', type=int, default=8); ap.add_argument('--step', type=int, default=4); ap.add_argument('--max_caps', type=int, default=0)
args = ap.parse_args()
sys.path.insert(0, '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice')
from memc import model, proc, LET, LETTERS, DEV
tok = proc.tokenizer
CAPD = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/' + args.capdir
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
VALL = sorted({x['video_rel'] for x in Q})
mine = args.videos.split(',') if args.videos else VALL[args.part::args.nparts]
RD = f'{args.out}/rec'; os.makedirs(RD, exist_ok=True)
B = args.B; MERGE = 4; KEEP_NEW = 4
def ntok(s): return len(tok.encode(s, add_special_tokens=False))
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def line(a, b, t): return f'From {mmss(a)} to {mmss(b)}: {t.strip()}'

# ---------------- batched greedy generation (left padding) ----------------
EOS = sorted({tok.convert_tokens_to_ids('<|im_end|>'), 248044} - {None})
def chat(p): return proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': p}]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
@torch.no_grad()
def generate(prompts, max_new, info=None):
    """greedy, left-padded sub-batches of --mb. info (list) receives per prompt: generated ids, pad length, hit-limit flag."""
    outs = []
    for i in range(0, len(prompts), args.mb):
        chunk = prompts[i:i + args.mb]
        tok.padding_side = 'left'
        enc = tok([chat(p) for p in chunk], return_tensors='pt', padding=True, add_special_tokens=False).to(DEV)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=EOS, pad_token_id=tok.pad_token_id)
        L = enc['input_ids'].shape[1]; npad = (enc['attention_mask'] == 0).sum(1).tolist()
        for j, o in enumerate(g):
            gen = o[L:].tolist(); cut = next((k for k, t in enumerate(gen) if t in EOS), None)
            outs.append(tok.decode(gen, skip_special_tokens=True).strip())
            if info is not None: info.append(dict(ids=gen[:cut] if cut is not None else gen, pad=npad[j], hit=cut is None, sub=len(chunk)))
    return outs

MERGE_PROMPT = ('Below are consecutive notes about a long video, in time order. Merge them into ONE note of at most 50 words that covers '
                'the whole span. Keep names, {ids}on-screen text, numbers and the order of events. Write only the merged note.\n\n')
def merge_prompt(items, ids=False):
    return MERGE_PROMPT.format(ids='entity ids (like E3), ' if ids else '') + '\n'.join(line(a, b, t) for (a, b, t, _) in items)

def oldest_run(items, n_protect):
    """index of the oldest run of MERGE consecutive same-level items among items[:-n_protect]; None if none."""
    lim = len(items) - n_protect
    for i in range(0, lim - MERGE + 1):
        lv = items[i][3]
        if all(items[j][3] == lv for j in range(i, i + MERGE)): return i
    return None

# ---------------- record states ----------------
class Multi:
    def __init__(s, caps): s.caps = caps; s.k = 0; s.items = []; s.pending = None; s.log = []; s.done = False
    def text(s): return '\n'.join(line(a, b, t) for (a, b, t, _) in s.items)
    def want(s):
        """advance until a merge is needed; return a prompt or None (finished)."""
        while True:
            if ntok(s.text()) > B:
                i = oldest_run(s.items, KEEP_NEW)
                if i is None: i = oldest_run(s.items, 0)
                if i is None:   # cannot merge (should not happen): drop oldest
                    s.items.pop(0); continue
                s.pending = i; return merge_prompt(s.items[i:i + MERGE])
            if s.k >= len(s.caps): s.done = True; return None
            (a, b), t = s.caps[s.k]; s.items.append((a, b, t, 0)); s.k += 1
    def put(s, out):
        i = s.pending; grp = s.items[i:i + MERGE]
        s.items[i:i + MERGE] = [(grp[0][0], grp[-1][1], out, grp[0][3] + 1)]; s.log.append(dict(op='merge', level=grp[0][3] + 1, out=out)); s.pending = None

NOTE_HEAD = ('You keep running notes about a long video while watching it. The notes have a table of people and objects (with ids) and a '
             'timeline of events. Below are the current notes and descriptions of the newest part of the video. Update the notes by writing '
             'operation lines only, one per line, in exactly these forms:\n'
             'NEW: <short description of a person or object that is not yet in the table>\n'
             'SEEN: E<id> | <optional new detail, a few words>\n'
             'EVENT: <one sentence about what happens in this part; refer to people and objects by id, e.g. E3>\n'
             'Use SEEN when a person or object already in the table appears again (the same one), and NEW only for a new one. '
             'New entries get ids {nxt}, {nxt2}, ... in the order you write them. Write at most 4 NEW, 6 SEEN and 2 EVENT lines. '
             'Keep names, on-screen text and numbers exactly. Do not copy the notes.\n\n')
class Notes:
    def __init__(s, caps):
        s.caps = caps; s.k = 0; s.ent = {}; s.nid = 1; s.tl = []; s.pending = None; s.log = []; s.done = False; s.nparse = [0, 0]
    def ent_text(s):
        rows = []
        for i, e in s.ent.items():
            d = ('; details: ' + '; '.join(e['det'][-2:])) if e['det'] else ''
            rows.append(f"E{i}: {e['desc']}; first {mmss(e['first'])}, last {mmss(e['last'])}, seen in {e['seen']} parts{d}")
        return '\n'.join(rows)
    def tl_text(s): return '\n'.join(line(a, b, t) for (a, b, t, _) in s.tl)
    def text(s): return 'People and objects:\n' + (s.ent_text() or '(none yet)') + '\nTimeline:\n' + (s.tl_text() or '(none yet)')
    def want(s):
        while True:
            if ntok(s.text()) > B:
                if ntok(s.tl_text()) > 0.6 * B:
                    i = oldest_run(s.tl, KEEP_NEW)
                    if i is None: i = oldest_run(s.tl, 0)
                    if i is not None: s.pending = ('merge', i); return merge_prompt(s.tl[i:i + MERGE], ids=True)
                    s.tl.pop(0); continue
                if s.ent:
                    j = min(s.ent, key=lambda i: (s.ent[i]['seen'], s.ent[i]['last'])); s.log.append(dict(op='drop', id=j)); del s.ent[j]; continue
                s.tl.pop(0); continue
            if s.k >= len(s.caps): s.done = True; return None
            new = s.caps[s.k:s.k + args.step]; s.cur = (new[0][0][0], new[-1][0][1]); s.k += len(new)
            p = NOTE_HEAD.format(nxt=f'E{s.nid}', nxt2=f'E{s.nid + 1}') + 'Current notes:\n' + s.text() + '\n\nNewest part of the video:\n' + \
                '\n'.join(line(a, b, t) for (a, b), t in new) + '\n\nOperation lines:'
            s.pending = ('step', None); return p
    def put(s, out):
        kind, i = s.pending; s.pending = None
        if kind == 'merge':
            grp = s.tl[i:i + MERGE]; s.tl[i:i + MERGE] = [(grp[0][0], grp[-1][1], out, grp[0][3] + 1)]; s.log.append(dict(op='merge', out=out)); return
        a, b = s.cur; nn = ns = ne = 0; ok = bad = 0
        for ln in out.splitlines():
            ln = re.sub(r'^\s*(?:[-*•]+|\d+[.)])\s*', '', ln).replace('**', '').strip()
            m = re.match(r'^(NEW|SEEN|EVENT)\s*:\s*(.+)$', ln, re.I)
            if not m: bad += bool(ln); continue
            op, body = m.group(1).upper(), m.group(2).strip()
            if op == 'NEW':
                mid = re.match(r'^E(\d+)\b', body, re.I)
                body = re.sub(r'^E\d+\s*[:\-–]?\s*', '', body, flags=re.I).strip()
                if body.startswith('(') and body.endswith(')'): body = body[1:-1].strip()
                # the model often numbers its own NEW lines; use its id when it is unused and not below the next free id,
                # so the ids it cites in SEEN/EVENT lines of the same output point to the right entity
                if mid and int(mid.group(1)) >= s.nid and int(mid.group(1)) not in s.ent: s.nid = int(mid.group(1))
                if nn < 4 and body: s.ent[s.nid] = dict(desc=' '.join(body.split()[:20]), first=a, last=b, seen=1, det=[]); ok += 1
                s.nid += 1; nn += 1          # id consumed even when dropped, so ids cited later in this output stay aligned
            elif op == 'SEEN':
                mm = re.match(r'^((?:E\d+\s*(?:,|\band\b|&)?\s*)+)\s*(?:\([^)]*\))?\s*[|:,\-–]?\s*(.*)$', body, re.I)
                hit = False
                if mm:
                    det = mm.group(2).strip().rstrip(')').strip()
                    for idx in [int(t) for t in re.findall(r'E(\d+)', mm.group(1), re.I)]:
                        if idx in s.ent and ns < 6:
                            e = s.ent[idx]
                            if e['last'] < b: e['seen'] += 1
                            e['last'] = b
                            if det: e['det'] = (e['det'] + [' '.join(det.split()[:12])])[-2:]
                            ns += 1; hit = True
                ok += hit; bad += (not hit)
            elif op == 'EVENT' and ne < 2:
                s.tl.append((a, b, ' '.join(body.split()[:40]), 0)); ne += 1; ok += 1
        s.nparse[0] += ok; s.nparse[1] += bad; s.log.append(dict(op='step', t=[a, b], out=out))

def uni_rec(caps):
    stride = 1
    def txt(st, upto): return '\n'.join(line(a, b, t) for j, ((a, b), t) in enumerate(caps[:upto]) if j % st == 0)
    for k in range(1, len(caps) + 1):     # online: stride doubles when the kept set exceeds B
        while ntok(txt(stride, k)) > B: stride *= 2
    return txt(stride, len(caps)), stride
def unifill_rec(caps):
    """online: add each caption; while over B, drop the oldest kept caption off the stride skeleton (index % stride != 0);
    only when none is left, double the stride. Ends with the skeleton plus a recent tail, <= B at every step."""
    stride = 1; kept = []
    def txt(): return '\n'.join(line(*caps[i][0], caps[i][1]) for i in kept)
    for k in range(len(caps)):
        kept.append(k)
        while ntok(txt()) > B:
            off = [j for j in kept if j % stride != 0]
            if off: kept.remove(off[0])
            else: stride *= 2
    return txt(), stride
def recent_rec(caps):
    out = []
    for (a, b), t in reversed(caps):
        if ntok('\n'.join([line(a, b, t)] + out)) > B: break
        out.insert(0, line(a, b, t))
    return '\n'.join(out)

QT = {}
for x in Q: QT[x['video_rel']] = min(QT.get(x['video_rel'], 1e18), float(x['realtime']))
def load_caps(v):
    """captions in time order whose 16-s span ends at or before the earliest question of the video (no future captions)."""
    C = json.load(open(f'{CAPD}/{v}.json'))
    caps = [(tuple(ab), t) for ab, t in zip(C['chunk_times'], C['captions']) if ab[1] <= QT[v] + 1e-6]
    return caps[:args.max_caps] if args.max_caps else caps

if args.phase == 'build':
    import pickle
    if args.max_caps: assert 'smoke' in args.out, 'smoke builds (--max_caps) must write to a separate --out containing "smoke"'
    CK = f'{args.out}/ckpt'; os.makedirs(CK, exist_ok=True); CFG = dict(B=B, step=args.step, max_caps=args.max_caps, capdir=args.capdir, records=args.records)
    todo = [v for v in mine if not os.path.exists(f'{RD}/{v}.json')]
    S = {}
    for v in todo:
        if os.path.exists(f'{CK}/{v}.pkl'):
            S[v] = pickle.load(open(f'{CK}/{v}.pkl', 'rb')); assert S[v]['cfg'] == CFG, ('checkpoint settings differ', S[v]['cfg'], CFG); S[v]['t0'] = time.time() - S[v].get('wall_done', 0); print('resume', v, 'notes k', S[v]['notes'].k, flush=True)
        else:
            caps = load_caps(v); S[v] = dict(caps=caps, multi=Multi(caps if 'multi' in args.records else []), notes=Notes(caps if 'notes' in args.records else []), t0=time.time(), gen_s=0.0, n_gen=0,
                                             hit={'multi': 0, 'notes_step': 0, 'notes_merge': 0}, empty=0, cfg=CFG)
    rnd = 0; T0 = time.time()
    while S:
        jobs = []
        for v, st in S.items():
            for key in ('multi', 'notes'):
                o = st[key]
                if not o.done and o.pending is None:
                    p = o.want()
                    if p is not None: jobs.append((v, key, p))
        if jobs:
            t = time.time()
            # two calls: notes steps (<= 256 new tokens) and merges (<= 100)
            steps = [(v, k, p) for v, k, p in jobs if k == 'notes' and S[v]['notes'].pending[0] == 'step']
            merges = [(v, k, p) for v, k, p in jobs if not (k == 'notes' and S[v]['notes'].pending[0] == 'step')]
            res = {}; inf = {}
            for grp, mx in ((steps, 256), (merges, 100)):
                if not grp: continue
                info = []; outs = generate([p for _, _, p in grp], mx, info)
                for (v, k, _), o, d in zip(grp, outs, info):
                    res[(v, k)] = o; inf[(v, k)] = d
                    S[v]['hit'][k if k == 'multi' else ('notes_step' if mx == 256 else 'notes_merge')] += d['hit']; S[v]['empty'] += (o == '')
            dt = time.time() - t
            if args.max_caps:
                for v, k, p in jobs: S[v].setdefault('prompts', []).append(dict(key=k, prompt=p, out=res[(v, k)], **inf[(v, k)]))
            for (v, k), o in res.items():
                S[v][k].put(o); S[v]['gen_s'] += dt / len(res); S[v]['n_gen'] += 1
        rnd += 1
        for v in [v for v, st in S.items() if st['multi'].done and st['notes'].done]:
            st = S.pop(v); caps = st['caps']; u, stride = uni_rec(caps); uf, uf_stride = unifill_rec(caps); r = recent_rec(caps)
            rec = dict(video=v, B=B, max_caps=args.max_caps, capdir=args.capdir, records=args.records, n_caps=len(caps), dur=caps[-1][0][1] if caps else 0,
                       uni=u, uni_stride=stride, unifill=uf, unifill_stride=uf_stride, recent=r, multi=st['multi'].text(), notes=st['notes'].text(),
                       ntok={k: ntok(x) for k, x in [('uni', u), ('unifill', uf), ('recent', r), ('multi', st['multi'].text()), ('notes', st['notes'].text())]},
                       hit_limit=st['hit'], n_empty_out=st['empty'],
                       multi_levels=[it[3] for it in st['multi'].items], notes_parse_ok_bad=st['notes'].nparse,
                       n_entities_final=len(st['notes'].ent), next_entity_id=st['notes'].nid,
                       gen_s_share=round(st['gen_s'], 1), n_gen=st['n_gen'], wall_s=round(time.time() - st['t0'], 1),
                       log_multi=st['multi'].log, log_notes=st['notes'].log,
                       smoke_prompts=(lambda P: P[:4] + P[len(P) // 2:len(P) // 2 + 4] + P[-4:])(st.get('prompts', [])))
            json.dump(rec, open(f'{RD}/{v}.json.tmp', 'w')); os.replace(f'{RD}/{v}.json.tmp', f'{RD}/{v}.json')
            if os.path.exists(f'{CK}/{v}.pkl'): os.remove(f'{CK}/{v}.pkl')
            print(v, 'caps', len(caps), 'ntok', rec['ntok'], 'gen', rec['n_gen'], 'gen_s', rec['gen_s_share'], 'parse', rec['notes_parse_ok_bad'], flush=True)
        if rnd % 20 == 0:
            print('round', rnd, 'active', len(S), 'elapsed', round(time.time() - T0), 's/round', round((time.time() - T0) / rnd, 1), flush=True)
            for v, st in S.items():   # checkpoint between rounds (no job pending at this point)
                st['wall_done'] = time.time() - st['t0']
                pickle.dump(st, open(f'{CK}/{v}.pkl.tmp', 'wb')); os.replace(f'{CK}/{v}.pkl.tmp', f'{CK}/{v}.pkl')
    print('BUILD_DONE', flush=True)
    if args.max_caps:   # smoke: teacher-forced check of batched outputs under single-prompt forwards; one forced mixed-length batch
        @torch.no_grad()
        def tf(prompt, ids):
            if not ids: return 1.0, None
            p = tok(chat(prompt), return_tensors='pt', add_special_tokens=False).input_ids[0].tolist()
            x = torch.tensor([p + ids], device=DEV); lg = model(input_ids=x).logits[0, len(p) - 1:len(p) - 1 + len(ids)].argmax(-1).tolist()
            agree = [int(a == b) for a, b in zip(lg, ids)]; first = next((k for k, a in enumerate(agree) if not a), None)
            return sum(agree) / len(agree), first
        allp = []; rows = []
        for v in mine:
            R = json.load(open(f'{RD}/{v}.json')); allp += R['smoke_prompts']
        for d in allp:
            a, f = tf(d['prompt'], d['ids']); rows.append((a, f, d['pad'], d['sub'], d['key']))
        allp_s = sorted(allp, key=lambda d: ntok(d['prompt']))
        mixed = [allp_s[0]['prompt'], allp_s[-1]['prompt']]; info = []; generate(mixed, 256, info)
        for p, d in zip(mixed, info):
            a, f = tf(p, d['ids']); rows.append((a, f, d['pad'], d['sub'], 'forced_mixed'))
        for a, f, pad, sub, k in rows: print(f'TF agree {a:.3f} first_diff {f} pad {pad} sub {sub} {k}', flush=True)
        mean = sum(r[0] for r in rows) / len(rows)
        mixed_ok = all(r[0] >= 0.98 for r in rows if r[4] == 'forced_mixed')
        print('SMOKE teacher-forced token agreement mean', round(mean, 4), 'min', round(min(r[0] for r in rows), 3), 'n', len(rows),
              'bar: mean >= 0.98 and each forced mixed row >= 0.98 ->', 'PASS' if (mean >= 0.98 and mixed_ok) else 'FAIL', flush=True)
else:
    def qtext(x): return x['question'] + '\n' + '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(x['options']))
    HEAD = 'Notes written while watching earlier parts of the video:\n'
    @torch.no_grad()
    def score(notes, x):   # identical to lvb_captext.py
        msg = [{'role': 'user', 'content': [{'type': 'text', 'text': notes + qtext(x) + "\nAnswer with the option's letter from the given choices directly."}]}]
        t = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(t, return_tensors='pt', add_special_tokens=False).input_ids.to(DEV)
        g = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        return torch.stack([torch.logsumexp(g[LET[L]], 0) for L in LETTERS])[:len(x['options'])].cpu(), ids.shape[1]
    OUT = f'{args.out}/p{args.part}.jsonl' if not args.videos else f'{args.out}/smoke.jsonl'
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: done.add(json.loads(l)['id'])
            except Exception: pass
    fo = open(OUT, 'a')
    for v in mine:
        qs = [x for x in Q if x['video_rel'] == v and x['id'] not in done]
        if not qs: continue
        R = json.load(open(f'{RD}/{v}.json')); ov = VALL[(VALL.index(v) + 1) % len(VALL)]; assert ov != v
        Ro = json.load(open(f'{RD}/{ov}.json'))
        if 'smoke' not in args.out: assert R['max_caps'] == 0 and Ro['max_caps'] == 0, 'truncated smoke record in a full run'
        rows = []
        for x in qs:
            assert x['realtime'] + 1e-6 >= R['dur'], 'record would see captions after the question'
            r = dict(id=x['id'], video=v, task=x['task'], gt=x['gt'], other_video=ov, res={}, ntok={})
            conds = [('q_only', '')] + [(k, HEAD + R[k] + '\n') for k in ('uni', 'unifill', 'recent', 'multi', 'notes')]
            conds += [('multi_other', HEAD + Ro['multi'] + '\n'), ('notes_other', HEAD + Ro['notes'] + '\n')]
            for k, pre in conds:
                lg, n = score(pre, x); r['res'][k] = [round(float(t), 4) for t in lg]; r['ntok'][k] = n
            rows.append(json.dumps(r))
        fo.write(''.join(l + '\n' for l in rows)); fo.flush(); print(v, len(rows), flush=True)
    print('ALL_DONE', flush=True)

