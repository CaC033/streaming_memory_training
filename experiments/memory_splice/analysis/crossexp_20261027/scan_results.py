#!/usr/bin/env python3
"""Read-only scan of every results directory under experiments/*/results*.
Writes scan_dirs.json (per directory), scan_files.json (per parsed result file) into the analysis dir.
Accuracy: argmax of per-option scores vs answer, full precision, dedup by question key (later file overrides)."""
import os, re, json, sys, glob, time, collections
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
OUT = E + '/memory_splice/analysis/crossexp_20261027'
QS = {n: set(str(u) for u in json.load(open(f'{E}/memory_splice/data/qsets/{n}.json'))['uids'])
      for n in ['lvb1114', 'lvb974', 'lvb1114_multichunk']}
LET = 'ABCDEFGHIJ'
MAXPARSE = 400e6
def pattern(name):
    return re.sub(r'\d+', 'N', name)
def is_side(name):
    n = name.lower()
    return any(s in n for s in ['smoke', 'dummy', 'debug', 'test_', 'tmp', 'bak'])
def qkey(r):
    for k in ['uid', 'qid', 'question_id', 'q_uid']:
        if k in r: return k, str(r[k])
    comp = [k for k in ['sid', 'stream', 'sample', 'pair', 'video', 'idx', 'ask', 'pos', 'position', 'q', 'qi', 'i'] if k in r]
    if comp: return '+'.join(comp), '|'.join(str(r[k]) for k in comp)
    return None, None
def ans_idx(r):
    for k in ['answer', 'gt', 'label', 'ans', 'target']:
        if k in r:
            a = r[k]
            if isinstance(a, str) and len(a) == 1 and a.upper() in LET: return LET.index(a.upper())
            if isinstance(a, int): return a
            if isinstance(a, str) and a.isdigit(): return int(a)
            return None
    return None
def correct_of(v, a):
    """v: per-option scores list, or 0/1, or letter, or dict with scores."""
    if isinstance(v, list) and len(v) >= 2 and all(isinstance(x, (int, float)) for x in v):
        if a is None: return None
        m = max(v); return float(v.index(m) == a)
    if isinstance(v, bool): return float(v)
    if isinstance(v, (int, float)) and v in (0, 1): return float(v)
    if isinstance(v, str) and len(v) == 1 and v.upper() in LET and a is not None: return float(LET.index(v.upper()) == a)
    if isinstance(v, dict):
        for k in ['logits', 'lp', 'scores', 'logprobs', 'opt']:
            if k in v: return correct_of(v[k], a)
        for k in ['correct', 'acc', 'hit']:
            if k in v: return correct_of(v[k], a)
    return None
def flatten_res(res, prefix=''):
    out = {}
    for k, v in res.items():
        name = prefix + str(k)
        if isinstance(v, dict) and not any(x in v for x in ['logits', 'lp', 'scores', 'logprobs', 'opt', 'correct', 'acc', 'hit']):
            out.update(flatten_res(v, name + ' / '))
        else:
            out[name] = v
    return out
def rows_from_file(p):
    if p.endswith('.jsonl'):
        for line in open(p, encoding='utf-8', errors='replace'):
            line = line.strip()
            if not line: continue
            try: yield json.loads(line)
            except Exception: yield {'__bad__': 1}
    elif p.endswith('.json'):
        try: d = json.load(open(p))
        except Exception: return
        if isinstance(d, list):
            for r in d:
                if isinstance(r, dict): yield r
        elif isinstance(d, dict):
            for k in ['rows', 'results', 'questions', 'items', 'records']:
                if isinstance(d.get(k), list):
                    for r in d[k]:
                        if isinstance(r, dict): yield r
                    return
            yield {'__toplevel__': list(d.keys())[:60]}
def scan_file(p):
    info = {'path': p, 'size': os.path.getsize(p), 'n_lines': 0, 'kinds': collections.Counter(), 'keys': None,
            'n_q': 0, 'qkey': None, 'conds': {}, 'bad': 0, 'top': None}
    if info['size'] > MAXPARSE: info['skipped'] = 'too large'; return info, {}
    per = {}   # key -> (answer, video, {cond: correct})
    keys = collections.Counter()
    for r in rows_from_file(p):
        info['n_lines'] += 1
        if '__bad__' in r: info['bad'] += 1; continue
        if '__toplevel__' in r: info['top'] = r['__toplevel__']; continue
        info['kinds'][str(r.get('kind'))] += 1
        if info['n_lines'] <= 200: keys.update(r.keys())
        res = r.get('res')
        if r.get('kind') not in (None, 'q'): continue
        kn, kv = qkey(r)
        if kv is None: continue
        a = ans_idx(r)
        cc = {}
        if isinstance(res, dict):
            for c, v in flatten_res(res).items():
                x = correct_of(v, a)
                if x is not None: cc[c] = x
        else:
            for c in ['correct', 'pred', 'acc']:
                if c in r:
                    x = correct_of(r[c], a)
                    if x is not None: cc['<row ' + c + '>'] = x
        if cc:
            info['qkey'] = kn
            per[kv] = (r.get('video'), cc)
    info['keys'] = [k for k, _ in keys.most_common(80)]
    info['kinds'] = dict(info['kinds'])
    info['n_q'] = len(per)
    return info, per
def main():
    t0 = time.time()
    dirs, files = [], []
    roots = sys.argv[1:-1] if len(sys.argv) > 2 else (sorted(glob.glob(E + '/*/results*')) + sorted(glob.glob(E + '/*/data')))
    tag = sys.argv[-1] if len(sys.argv) > 2 else ''
    for root in roots:
        if not os.path.isdir(root): continue
        for dp, dn, fn in os.walk(root):
            dn.sort()
            depth = dp[len(root):].count('/')
            size = 0; ext = collections.Counter(); pats = collections.Counter(); mt = []
            for f in fn:
                fp = os.path.join(dp, f)
                try: st = os.stat(fp)
                except Exception: continue
                size += st.st_size; ext[os.path.splitext(f)[1] or '<none>'] += 1; pats[pattern(f)] += 1; mt.append(st.st_mtime)
            d = {'path': dp, 'depth': depth, 'n_files': len(fn), 'n_subdirs': len(dn), 'size': size, 'ext': dict(ext),
                 'patterns': dict(pats.most_common(12)), 'mtime_min': min(mt) if mt else None, 'mtime_max': max(mt) if mt else None,
                 'sample_files': sorted(fn)[:8]}
            if dp.endswith('/data') or '/data/' in dp:
                d['is_data'] = True
                if len(fn) > 2000 or depth > 2: dirs.append(d); continue  # do not parse data caches
            # parse result files in this dir
            groups = {'main': {}, 'side': {}}
            conds_by_file = {}
            for f in sorted(fn):
                fp = os.path.join(dp, f)
                if not (f.endswith('.jsonl') or (f.endswith('.json') and os.path.getsize(fp) < 80e6)): continue
                if len(fn) > 3000: break
                info, per = scan_file(fp)
                if per or info['n_lines']:
                    g = 'side' if is_side(f) else 'main'
                    info['group'] = g
                    conds = collections.Counter(c for _, cc in per.values() for c in cc)
                    info['conds'] = dict(conds)
                    files.append(info)
                    for k, v in per.items():
                        old = groups[g].get(k)
                        if old is None: groups[g][k] = v
                        else: groups[g][k] = (v[0], {**old[1], **v[1]})   # later file overrides per condition
            acc = {}
            for g, per in groups.items():
                if not per: continue
                keys = set(per)
                cond_stats = {}
                for c in dict.fromkeys(c for _, cc in per.values() for c in cc):
                    vals = [(k, cc[c]) for k, (vid, cc) in per.items() if c in cc]
                    ks = set(k for k, _ in vals)
                    st = {'n': len(vals), 'acc': sum(x for _, x in vals) / len(vals)}
                    for qn, qs in QS.items():
                        inq = [x for k, x in vals if k in qs]
                        st['n_in_' + qn] = len(inq)
                        st['acc_on_' + qn] = (sum(inq) / len(inq)) if inq else None
                    cond_stats[c] = st
                acc[g] = {'n_keys': len(keys), 'n_videos': len(set(v for v, _ in per.values())),
                          **{'overlap_' + qn: len(keys & qs) for qn, qs in QS.items()}, 'conds': cond_stats}
            d['acc'] = acc
            dirs.append(d)
    json.dump(dirs, open(OUT + f'/scan_dirs{tag}.json', 'w'))
    json.dump(files, open(OUT + f'/scan_files{tag}.json', 'w'))
    print('dirs', len(dirs), 'files', len(files), 'sec', round(time.time() - t0))
main()
