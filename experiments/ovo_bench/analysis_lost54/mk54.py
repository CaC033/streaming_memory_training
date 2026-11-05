
src=open('ovo_stream7.py').read()
def rep(a,b,n=1):
    global src
    assert src.count(a)==n,(a,src.count(a)); src=src.replace(a,b)
rep("ap.add_argument('--alpha', type=float, default=16.0, help='attention boost factor')",
    "ap.add_argument('--alpha', type=float, default=16.0, help='attention boost factor')\n"
    "ap.add_argument('--seed_index', default='', help='json {video: index in its ovo-03/ovo-04 part list}; per-video seed as ovo-04')\n"
    "ap.add_argument('--vidlist', default='', help='comma-separated video_rel list (ovo-54 selected videos)')\n"
    "ap.add_argument('--boost_only', type=int, default=0, help='1: answer only main, sdpa_ref, logcount and the boost readings')")
rep("if args.videos:\n    assert 'smoke' in OUT", "SIDX = json.load(open(args.seed_index)) if args.seed_index else None\nif args.vidlist:\n    vids = [u for u in args.vidlist.split(',') if u]\nelif args.videos:\n    assert 'smoke' in OUT")
rep("seed = args.seed * 100003 + vids.index(v); torch.manual_seed(seed); gen.manual_seed(seed)   # same store when re-streamed or resumed",
    "seed = args.seed * 100003 + (int(SIDX[v]) if SIDX is not None else vids.index(v)); torch.manual_seed(seed); gen.manual_seed(seed)   # ovo-54: ovo-04 per-video seed")
rep("    if has_ev: boosts.append(('boost_oracle', ((chk + 1) > ea) & (chk < eb) & stm, 1))",
    "    if has_ev:   # ovo-54: point evidence (ea == eb) -> the 1-s chunk that contains that second; spans unchanged from ovo-04\n"
    "        om = (chk == int(math.floor(ea))) if ea == eb else (((chk + 1) > ea) & (chk < eb))\n"
    "        boosts.append(('boost_oracle', om & stm, 1))")
rep("    # ---- retrieved caption text (ms-56 reference)", "    if args.boost_only: return res\n    # ---- retrieved caption text (ms-56 reference)")
rep("script='ovo_stream7'", "script='ovo_stream54', point_fix=1")
src='"""ovo_stream54.py (ovo-54) = ovo_stream7.py (md5 a87d79928975deb51dfcb72e5473f29d) with (1) boost_oracle mask fixed for point evidence\n(ev_a == ev_b: boost the 1-s chunk containing that second; other spans unchanged), (2) --seed_index (ovo-04 per-video seeds),\n(3) --vidlist, (4) --boost_only (skip caption readings). Everything else identical."""\n'+src
open('ovo_stream54.py','w').write(src)
print('ok')

