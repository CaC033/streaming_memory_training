#!/usr/bin/env python3
"""Recompute per-condition accuracy at full precision from every per-question result directory (read-only).
Writes cond_stats.json (one record per directory x condition x file-selection rule) and perq_long.csv.gz
(directory, condition, question key, correct) for LVBench-joinable directories into the analysis dir."""
import os, re, json, glob, gzip, csv, collections, math
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
OUT = E + '/memory_splice/analysis/crossexp_20261027'
LET = 'ABCDEFGHIJ'
QS = {n: [str(u) for u in json.load(open(f'{E}/memory_splice/data/qsets/{n}.json'))['uids']] for n in ['lvb1114', 'lvb974', 'lvb1114_multichunk']}
QSS = {k: set(v) for k, v in QS.items()}
SIDE = re.compile(r'smoke|dummy|debug|_train\.jsonl|screen', re.I)
stats, long_rows = [], []

def argmax(v):
    m = max(v); return v.index(m)
def ans_idx(a):
    if isinstance(a, str) and len(a) == 1 and a.upper() in LET: return LET.index(a.upper())
    if isinstance(a, (int, float)): return int(a)
    if isinstance(a, str) and a.strip().lstrip('-').isdigit(): return int(a)
    return None
def is_scores(v):
    return isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v)

def flatten(res, prefix='', rep=False):
    """Yield (condition name, score list). For representation dirs keep only 'logp'/'final' leaves."""
    for k, v in res.items():
        name = prefix + str(k)
        if isinstance(v, dict):
            if 'logits' in v and is_scores(v['logits']): yield name, v['logits']; continue
            yield from flatten(v, name + ' / ', rep)
        elif is_scores(v):
            if rep and str(k) not in ('logp', 'final'): continue
            yield name, v

def emit(dirname, rule, per, conds_order, nopt=None, lvb=False, extra=None):
    """per: key -> {cond: correct}; record stats per condition."""
    vids = {}
    for c in conds_order:
        vals = {k: d[c] for k, d in per.items() if c in d}
        if not vals: continue
        st = {'dir': dirname, 'rule': rule, 'cond': c, 'n': len(vals), 'acc': sum(vals.values()) / len(vals)}
        for qn, qs in QSS.items():
            sub = [x for k, x in vals.items() if k in qs]
            st['n_' + qn] = len(sub); st['acc_' + qn] = (sum(sub) / len(sub)) if sub else None
        if extra: st.update(extra)
        stats.append(st)
        if lvb and rule in ('main', 'main_by_mode', 'main_firstkept'):
            for k, x in vals.items(): long_rows.append((dirname, c, k, int(x)))

def standard(dirname, files_rule='main', lvb=True, nopt=4, rep=False, pattern='*.jsonl', keep='last', by_file_prefix=False):
    d = os.path.join(E, dirname)
    files = sorted(glob.glob(os.path.join(d, pattern)))
    if files_rule == 'main': files = [f for f in files if not SIDE.search(os.path.basename(f))]
    elif files_rule == 'evalkit': files = sorted(glob.glob(os.path.join(d, 'p*.jsonl')))
    elif files_rule == 'side': files = [f for f in files if SIDE.search(os.path.basename(f))]
    per, order, nrows, dup, dup_disagree, videos = {}, {}, 0, 0, 0, {}
    for f in files:
        for line in open(f, encoding='utf-8', errors='replace'):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except Exception: continue
            if r.get('kind') not in (None, 'q'): continue
            key = r.get('uid', r.get('qid'))
            if key is None or not isinstance(r.get('res'), dict): continue
            key = str(key); a = ans_idx(r.get('answer'))
            if a is None: continue
            if files_rule == 'evalkit' and key not in QSS['lvb1114']: continue
            nrows += 1
            cc = {}
            pre = (os.path.basename(f).split('_p')[0] + ' / ') if by_file_prefix else ''
            for c, v in flatten(r['res'], rep=rep):
                vv = v[:nopt] if (nopt and lvb) else v
                cc[pre + c] = float(argmax(vv) == a); order.setdefault(pre + c, None)
            if not lvb:   # NExT-QA: also pool each condition over the asks (distances) of a question
                pool = collections.defaultdict(list)
                for c, x in list(cc.items()):
                    m = re.match(r'^(-?\d+) / (.+)$', c)
                    if m: pool[m.group(2) + ' [pooled over asks]'].append(x)
                for c, xs in pool.items(): cc[c] = sum(xs) / len(xs); order.setdefault(c, None)
            if key in per and keep == 'first':
                dup += 1
                if any(per[key].get(c) is not None and per[key][c] != x for c, x in cc.items()): dup_disagree += 1
                for c, x in cc.items(): per[key].setdefault(c, x)
            elif key in per:
                dup += 1
                if any(per[key].get(c) is not None and per[key][c] != x for c, x in cc.items()): dup_disagree += 1
                per[key].update(cc)            # later file overrides, as in evalkit
            else: per[key] = cc
            videos[key] = r.get('video')
    emit(dirname, files_rule, per, list(order), lvb=lvb,
         extra={'files': len(files), 'rows': nrows, 'dup_rows': dup, 'dup_rows_disagree': dup_disagree,
                'n_keys': len(per), 'n_videos': len(set(videos.values()))})
    return per

# ---------------- directory lists ----------------
LVB_STD = ['beacon_lvb', 'beacon2_lvb', 'lvb_boost', 'lvb_boost2', 'lvb_boost3', 'lvb_capcheck', 'lvb_capevid', 'lvb_capstate',
           'lvb_card2_pilot', 'lvb_coarse', 'lvb_coarse2', 'lvb_evonly', 'lvb_fact', 'lvb_forkcap', 'lvb_forkread', 'lvb_full', 'lvb_fut',
           'lvb_gm2', 'lvb_reader', 'lvb_reader2', 'lvb_rebuild', 'lvb_reenc', 'lvb_renorm', 'lvb_route3', 'lvb_seg', 'lvb_store',
           'lvb_textstream', 'lvb_ttt', 'lvb_ttt2', 'lvb_unified', 'lvc', 'lvg', 'lvj', 'lvm', 'lvrt', 'lvrt2', 'tstate_lvb']
LVB_SMOKE = ['lvb_card2_smoke', 'lvb_card2_smoke2', 'lvb_card2_smoke3', 'lvb_forkcap_smoke', 'lvb_forkcap_smoke2', 'lvb_forkread_smoke2',
             'lvb_gm2_smoke', 'lvb_rebuild_smoke', 'lvb_ttt_smoke', 'lvb_ttt_smoke2', 'lvb_ttt_smoke3', 'lvm_smoke']
LVB_REP = ['rep_flip', 'rep_ttt']
NQ_STD = ['base', 'beacon_nq', 'beacon2_nq', 'blackmodel_real', 'c4ev_base_avg', 'c4ev_base_exact', 'c4ev_c4_sem_avg', 'c4ev_c4_sem_exact',
          'c4ev_c4_single_exact', 'c4ev_c4_time_exact', 'c5ev_base_exact', 'c5ev_c5_sem', 'c5ev_c5_time', 'c6ev_base_exact', 'c6ev_c6_sem',
          'c6ev_c6_time', 'c_black_real', 'c_mem_blackev', 'c_mem_real', 'cr_c_mem', 'cr_r_cosine', 'cr_r_fifo', 'cr_r_single', 'dal_cosine',
          'dal_time', 'evbud', 'evc', 'evdiag', 'evj', 'evm64', 'evm_m128', 'evm_m16', 'evm_m64', 'evm_rec16', 'evm_rec64', 'evrep', 'evrt',
          'evrt2', 'evrt3', 'evrt4', 'evrt5', 'evrt6', 'gist', 'landmark', 'mem_blackev', 'mem_real', 'orc_oracle_all', 'orc_oracle_deep',
          'orc_time', 'r_cosine_real', 'r_fifo_real', 'r_learned_blackev', 'r_learned_real', 'r_single_real', 'reader_c', 'route_base_K2',
          'route_base_K4', 'route_sem_K2', 'route_sem_K4', 'route_time_K2', 'route_time_K4', 'tsel', 'tsel_res', 'tstate_nq']
for n in LVB_STD:
    standard('memory_splice/results/' + n, 'main')
    if glob.glob(os.path.join(E, 'memory_splice/results', n, 'p*.jsonl')): standard('memory_splice/results/' + n, 'evalkit')
    if any(SIDE.search(os.path.basename(f)) for f in glob.glob(os.path.join(E, 'memory_splice/results', n, '*.jsonl'))):
        standard('memory_splice/results/' + n, 'side')
for n in ['lvb_full', 'lvb_seg', 'lvb_route3']: standard('memory_splice/results/' + n, 'main_firstkept', keep='first')
for n in ['c4ev_c4_single_exact', 'cr_c_mem']: standard('memory_splice/results/' + n, 'main_firstkept', lvb=False, keep='first')
standard('memory_splice/results/lvb_renorm', 'main_by_mode', by_file_prefix=True)
for n in LVB_SMOKE: standard('memory_splice/results/' + n, 'main')
for n in LVB_REP: standard('memory_splice/results/' + n, 'main', rep=True)
standard('memory_splice/textmem/qa', 'main')
for n in NQ_STD: standard('memory_splice/results/' + n, 'main', lvb=False)
for n in ['evrt4', 'evrt5', 'evrt6']:   # h = held-out (leaky) streams, t = clean test streams
    standard('memory_splice/results/' + n, 'main_h', lvb=False, pattern='h*.jsonl')
    standard('memory_splice/results/' + n, 'main_t', lvb=False, pattern='t*.jsonl')

# ---------------- custom formats ----------------
def custom(dirname, rule, per, lvb, order=None):
    order = order or list(dict.fromkeys(c for d in per.values() for c in d))
    emit(dirname, rule, per, order, lvb=lvb, extra={'n_keys': len(per)})

# lvu-11 offline 768 frames
per = {}
for f in sorted(glob.glob(E + '/lvu_oracle_ecbench/results/lvb768_9b/*.json')):
    for r in json.load(open(f))['results']:
        per[str(r['uid'])] = {'offline 768 uniform frames': float(argmax(r['logprobs'][:4]) == ans_idx(r['answer']))}
custom('lvu_oracle_ecbench/results/lvb768_9b', 'main', per, True)
# ms-38 evidence-only rows
per = {}
for r in json.load(open(E + '/memory_splice/results/lvb_evonly_rows.json')):
    per[str(r['uid'])] = {k: float(v) for k, v in r.items() if k not in ('uid', 'video', 'span', 'qtype', 'count') and v is not None}
custom('memory_splice/results/lvb_evonly_rows.json', 'main', per, True)
# lvu-12/13/14 zoom files
Z = E + '/lvu_oracle_ecbench/results/'
for fn, kind in [('lvb_howmany_zoom.json', 'logits'), ('lvb_howmany_zoom_rows.json', 'binary'), ('lvb_howmany_zoom_dense.json', 'logits'),
                 ('lvb_howmany_zoom_dense_rows.json', 'binary'), ('lvb_howmany_zoom_long_all.json', 'logits'), ('lvb_howmany_zoom_long_rows.json', 'binary')]:
    per = {}
    for r in json.load(open(Z + fn)):
        a = ans_idx(r.get('answer', r.get('ans')))
        d = {}
        for k, v in r.items():
            if kind == 'logits' and is_scores(v) and a is not None: d[k] = float(argmax(v[:4]) == a)
            if kind == 'binary' and k not in ('uid', 'len', 'ts', 'nf') and isinstance(v, int) and v in (0, 1) and not k.startswith(('tok', 'f1', 'f2')): d[k] = float(v)
        per[str(r['uid'])] = d
    custom('lvu_oracle_ecbench/results/' + fn, 'main', per, True)
# lvu-08 streaming toy
for dn in ['stream4_toy', 'stream4_toy_v2']:
    per = {}
    for f in sorted(glob.glob(Z + dn + '/*.json')):
        for r in json.load(open(f))['results']:
            a = ans_idx(r['answer'])
            per[f"{r['uid']}|{r['dist']}"] = {f"dist {r['dist']} / {k}": float(argmax(r[k][:4]) == a) for k in ['full_history', 'recent_kv', 'recent_only', 'evidence_only'] if is_scores(r.get(k))}
    custom('lvu_oracle_ecbench/results/' + dn, 'main', per, False)
# MaLoW
for fn, lvb in [('full_rows.json', False), ('lvb_rows.json', True)]:
    per = {}
    for r in json.load(open(E + '/malow_control/results/' + fn)):
        key = str(r['uid']) if 'uid' in r else str(r['id'])
        per[key] = {k[len('correct_'):]: float(v) for k, v in r.items() if k.startswith('correct_') and v is not None}
        if 'task' in r:
            for k, v in list(per[key].items()): per[key][f"{r['task']} / {k}"] = v
    custom('malow_control/results/' + fn, 'main', per, lvb)
# EC-Bench counting (exact match and mean absolute error)
def num(x):
    try: return float(x)
    except Exception:
        m = re.findall(r'-?\d+\.?\d*', str(x)); return float(m[0]) if m else None
for dn in ['toy', 'toy_v2', 'pilot_v3', 'pilot_c4kv', 'pilot_c4kv_v2', 'nonoracle_v1', 'nonoracle_q35', 'nonoracle_q35_9b', 'oracle_q35', 'oracle_q35_9b', 'oracle_9b_full', 'nonoracle_9b_full']:
    per, abserr = {}, collections.defaultdict(list)
    for f in sorted(glob.glob(Z + dn + '/raw/*.json')):
        r = json.load(open(f)); gt = num(r.get('gt'))
        d = {}
        for k in r:
            if k.endswith('_out') and k[:-4] in r:
                p = num(r[k[:-4]])
                if p is None or gt is None: continue
                d[k[:-4]] = float(p == gt); abserr[k[:-4]].append(abs(p - gt))
        per[str(r['qid'])] = d
    custom('lvu_oracle_ecbench/results/' + dn + '/raw', 'main', per, False)
    for st in stats:
        if st['dir'] == 'lvu_oracle_ecbench/results/' + dn + '/raw' and st['cond'] in abserr:
            st['mae'] = sum(abserr[st['cond']]) / len(abserr[st['cond']]); st['metric'] = 'exact count match'
# StreamTTT grids and OVO, SALMONN
for dn, pat in [('toy_streamttt_lvbench/results', 'grid_*.jsonl'), ('toy_streamttt_lvbench/results_ctrl', '*.jsonl'), ('toy_streamttt_lvbench/results_ovo', '*.jsonl')]:
    per = {}
    for f in sorted(glob.glob(os.path.join(E, dn, pat))):
        for line in open(f):
            r = json.loads(line)
            lg = r.get('logits'); a = ans_idx(r.get('answer', r.get('gt')))
            if not is_scores(lg) or a is None: continue
            per.setdefault(f"{r['uid']}|{r.get('d')}", {})[f"d {r.get('d')} / {r['cond']}"] = float(argmax(lg) == a)
    custom(dn + '/' + pat, 'main', per, False)
per = {}
for f in sorted(glob.glob(E + '/toy_salmonn_s/results/elvim_part*.jsonl')):
    for line in open(f):
        r = json.loads(line); gt = ans_idx(r['gt'])
        per[str(r['qid'])] = {c: float(argmax(r[c]['logits']) == gt) for c in ['C1', 'C0', 'Cr', 'Cg'] if isinstance(r.get(c), dict)}
custom('toy_salmonn_s/results/elvim_part*.jsonl', 'main', per, False)
# ms-43 / ms-45 localisation: hit@k from ranks (both 0- and 1-based readings recorded)
for fn in ['index_ranks.jsonl', 'trained_ranks.jsonl']:
    per0, per1 = {}, {}
    for line in open(E + '/memory_splice/results/loc/' + fn):
        r = json.loads(line)
        for m, rk in r['ranks'].items():
            if not rk: continue
            for k in (1, 3, 12):
                per0.setdefault(str(r['uid']), {})[f'{m} hit@{k} (0-based ranks)'] = float(min(rk) < k)
                per1.setdefault(str(r['uid']), {})[f'{m} hit@{k} (1-based ranks)'] = float(min(rk) <= k)
    custom('memory_splice/results/loc/' + fn, 'rank0', per0, False); custom('memory_splice/results/loc/' + fn, 'rank1', per1, False)
per = {}
for f in sorted(glob.glob(E + '/memory_splice/results/loc/probe/p*.jsonl')):
    for line in open(f):
        r = json.loads(line); ct = r['chunk_times']; sc = r['score']
        ev = [i for i, t in enumerate(ct) if (t[0] if isinstance(t, list) else t) <= r['b'] and ((t[1] if isinstance(t, list) else t + 16) >= r['a'])]
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        per[str(r['uid'])] = {f'yes/no probe hit@{k}': float(any(i in ev for i in order[:k])) for k in (1, 3, 12)}
custom('memory_splice/results/loc/probe', 'main', per, False)
# Breakfast interleave questions: record what fields exist
bfk = collections.Counter()
for f in sorted(glob.glob(Z + 'bf_interleave/*.json'))[:20]:
    for q in json.load(open(f)).get('questions', []): bfk.update(q.keys())
json.dump(stats, open(OUT + '/cond_stats.json', 'w'))
with gzip.open(OUT + '/perq_long.csv.gz', 'wt') as fh:
    w = csv.writer(fh); w.writerow(['dir', 'cond', 'key', 'correct']); w.writerows(long_rows)
print('stats', len(stats), 'long', len(long_rows), 'bf_interleave question keys', dict(bfk))
