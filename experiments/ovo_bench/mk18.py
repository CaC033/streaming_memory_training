
src = open('ovo_stream17.py').read()
def rep(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:90], src.count(old)); src = src.replace(old, new)
DOC = ('"""ovo_stream18.py (ovo-18): ovo_stream17.py with (1) denser keyframes: --moments -1 = per event min(--kmax, max(4, ceil(len_s * --kpps)))\n'
       'frame pairs (default one pair per 2 s, at most 16); (2) two records from the SAME level-0 event texts: record (multi rule: oldest run of 4\n'
       'same-level items merged, as ovo-17) and record_sem (content merge: among items except the newest 4, the adjacent pair with the highest\n'
       'cosine of their span-mean layer-23 visual features is merged by the same text-only call; feature = duration-weighted mean). Readings:\n'
       'main; rec / rec_m; sem / sem_m; other / other_m / other_sem_m (previous video of this part); hr_m."""\n')
src = DOC + src
rep("ap.add_argument('--moments', type=int, default=4);", "ap.add_argument('--moments', type=int, default=4); ap.add_argument('--kpps', type=float, default=0.5); ap.add_argument('--kmax', type=int, default=16);")
rep("s.hits = 0; s.dt = 0.0; s.vtok = 0;", "s.hits = 0; s.dt = 0.0; s.vtok = 0; s.npairs = 0;")
rep("record=IR.text(), ", "record=IR.text(), record_sem=RUN['ir2'].text(), levels_sem=[it[3] for it in RUN['ir2'].items], n_merge_sem=RUN['ir2'].nmerge, merge_sem_s=round(RUN['ir2'].mt, 1), record_sem_tok=ntok_(RUN['ir2'].text()), kpps=args.kpps, kmax=args.kmax, n_pairs=IR.npairs, ")
SEM = r"""
class SemRec(InRec):
    # ovo-18 content merge: adjacent pair (outside the newest 4) with the most similar span-mean visual feature
    def __init__(s): super().__init__(); s.Fe = []
    def add(s, a_, b_, t_, f):
        assert f is not None
        s.items.append((a_, b_, t_, 0)); s.Fe.append((f, float(b_ - a_)))
        while ntok_(s.text()) > args.recB:
            lim = len(s.items) - 4
            if lim < 2: s.items.pop(0); s.Fe.pop(0); continue
            sims = [float(F.cosine_similarity(s.Fe[i][0], s.Fe[i + 1][0], 0)) for i in range(lim - 1)]
            i = int(np.argmax(sims)); g = s.items[i:i + 2]; t1 = time.time()
            out = gen_text(MERGE_P + '\n'.join(line_(a, b, t) for (a, b, t, _) in g)); s.mt += time.time() - t1; s.nmerge += 1
            (f1, w1), (f2, w2) = s.Fe[i], s.Fe[i + 1]
            s.items[i:i + 2] = [(g[0][0], g[-1][1], out, max(g[0][3], g[1][3]) + 1)]; s.Fe[i:i + 2] = [((f1 * w1 + f2 * w2) / (w1 + w2), w1 + w2)]
RUN = {'ir': None}
"""
rep("RUN = {'ir': None}\n", SEM)
rep("f_ = H23[k].float().mean(0) if k in H23 else None", "f_ = H23[k].float().mean(0) if k in H23 else None; (RUN['cf'].__setitem__(k, f_) if f_ is not None else None)")
rep("""                        for i_ in range(args.moments):
                            t1_ = a_ + (i_ + 0.5) * (b_ - a_) / args.moments;""", """                        nm_ = args.moments if args.moments > 0 else min(args.kmax, max(4, math.ceil((b_ - a_) * args.kpps - 1e-9)))
                        for i_ in range(nm_):
                            t1_ = a_ + (i_ + 0.5) * (b_ - a_) / nm_;""")
rep("torch.cuda.synchronize(); IR.vtok += nv_", "torch.cuda.synchronize(); IR.vtok += nv_; IR.npairs += nm_")
rep("IR.add(a_, b_, txt); IR.e0 = endk + 1", """IR.add(a_, b_, txt)
                    fe_ = [RUN['cf'].pop(cc) for cc in range(a_, b_) if cc in RUN['cf']]; assert fe_, (v, a_, b_)
                    RUN['ir2'].add(a_, b_, txt, torch.stack(fe_).mean(0)); RUN['ir2'].e0 = endk + 1; IR.e0 = endk + 1""")
rep("    RUN['ir'] = InRec()\n", "    RUN['ir'] = InRec(); RUN['ir2'] = SemRec(); RUN['cf'] = {}\n")
old_t = "    texts = [('rec', own, v)]\n"
rep(old_t, "    own2 = RUN['ir2'].text(); assert own2\n    texts = [('rec', own, v), ('sem', own2, v)]\n")
rep("        texts.append(('other', Ro_['record'], vids[iv - 1]))", "        assert Ro_['kpps'] == args.kpps and Ro_['kmax'] == args.kmax\n        texts.append(('other', Ro_['record'], vids[iv - 1])); texts.append(('other_sem', Ro_['record_sem'], vids[iv - 1]))")
rep("        if name in ('rec', 'other'): put(name,", "        if name in ('rec', 'sem', 'other'): put(name,")
rep("script='ovo_stream17'", "script='ovo_stream18'")
open('ovo_stream18.py', 'w').write(src); print('ok', len(src))

