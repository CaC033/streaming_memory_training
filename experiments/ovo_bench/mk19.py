
src = open('ovo_stream18o.py').read()
def rep(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:90], src.count(old)); src = src.replace(old, new)
src = ('"""ovo_stream19.py (ovo-20): reading-only run (no writing) on saved records (--recload, mechanical record of ovo-18 / ovo-19), cut to the\n'
       'question time (items ending <= k + 1 s). Readings: main; rec / rec_m (as before); hint / hint_m (cautionary header); old_m / old_hint_m (same\n'
       'budget, the OLDEST store entries dropped instead of the lowest-score ones); other_m / other_hint_m / other_old_hint_m (previous video of this part,\n'
       'its full saved record)."""\n') + src
rep("ap.add_argument('--skip_boost'", "ap.add_argument('--recload', default='', help='saved record folder under results/ (ovo-20)')\nap.add_argument('--skip_boost'")
R19 = r"""
HINT_HEAD = ('Notes written while watching earlier parts of the video (they may be incomplete or inaccurate; use them only as background '
             'and rely on the video for details):\n')
def rec_at(path, k):
    R_ = json.load(open(path)); keep = []
    for ln in R_['record'].split('\n'):
        m_ = re.match(r'From (\d+):(\d+) to (\d+):(\d+):', ln)
        if m_ and int(m_[3]) * 60 + int(m_[4]) <= k + 1: keep.append(ln)
    return '\n'.join(keep), R_
def sem_reads19(S, cache, mp, x, v, k, base, kind, chk, score, cnt, st_i, nst, full_tok, TS):
    res = []; nall = len(kind)
    def put(name, lg, n_read, **extra):
        pred = int(lg.argmax()); r = dict(base, reading=name, logits=[round(float(t), 4) for t in lg], pred=pred, gt=x['gt'], correct=int(pred == x['gt']), n_read=int(n_read), **extra)
        r['retention'] = round(r['n_read'] / full_tok, 4); res.append(r)
    put('main', ask(S, cache, mp, x), nall, n_store=nst)
    qq = qtext(x)
    def ntext(nt): return len(proc.tokenizer.encode('\n' + nt + qq, add_special_tokens=False)) - len(proc.tokenizer.encode('\n' + qq, add_special_tokens=False))
    def drop(n, mode):
        o = st_i[score[st_i].argsort()] if mode == 'low' else st_i[torch.sort(chk[st_i], stable=True).indices]
        dr = o[:min(n, len(o))]; keepm = torch.ones(nall, dtype=torch.bool, device=DEV); keepm[dr] = False; ki = keepm.nonzero().squeeze(1)
        return {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}, len(ki), len(dr)
    RLD = os.path.join(B, 'results', args.recload)
    own, R_ = rec_at(f'{RLD}/{RP(v)}.json', k); assert R_['video'] == v and R_['mode'] == 2
    cut = int(own != R_['record'])
    reads = [('rec', NOTE_HEAD, own, None), ('rec_m', NOTE_HEAD, own, 'low'), ('hint', HINT_HEAD, own, None), ('hint_m', HINT_HEAD, own, 'low'),
             ('old_m', NOTE_HEAD, own, 'old'), ('old_hint_m', HINT_HEAD, own, 'old')]
    iv = vids.index(v); src_o = None
    if iv > 0:
        src_o = vids[iv - 1]; Ro_ = json.load(open(f'{RLD}/{RP(src_o)}.json')); assert Ro_['video'] == src_o != v
        reads += [('other_m', NOTE_HEAD, Ro_['record'], 'low'), ('other_hint_m', HINT_HEAD, Ro_['record'], 'low'), ('other_old_hint_m', HINT_HEAD, Ro_['record'], 'old')]
    for name, head, txt, mode in reads:
        notes = (head + txt + '\n') if txt else ''; n_txt = ntext(notes) if notes else 0; srcv = src_o if name.startswith('other') else v
        if mode is None: put(name, ask(S, cache, mp, x, notes=notes), nall + n_txt, n_text=n_txt, src_video=srcv, rec_cut=cut); continue
        kvm, nk, nd = drop(n_txt, mode); assert nk + n_txt <= args.M, (nk, n_txt)
        put(name, ask(S, cache, mp, x, kv=kvm, notes=notes), nk + n_txt, n_text=n_txt, n_dropped=nd, src_video=srcv, rec_cut=cut); del kvm
    return res

"""
rep("\ndef run_video(v, S, wh, prev_store, only_other=False, have=frozenset()):", R19 + "\ndef run_video(v, S, wh, prev_store, only_other=False, have=frozenset()):")
rep("out = sem_reads17(S, cache", "out = sem_reads19(S, cache")
rep("script='ovo_stream18o'", "script='ovo_stream19'")
open('ovo_stream19.py', 'w').write(src); print('ok')

