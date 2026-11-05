
src = open('ovo_stream18.py').read()
def rep(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:90], src.count(old)); src = src.replace(old, new)
src = ('"""ovo_stream18o.py (ovo-19, OVO-Bench): ovo_stream18.py + --no_caps (skip the LVBench caption check), --no_hr (no offline high-res reading),\n'
       'record files named with / -> __ (OVO video_rel has folders), keyframes decoded from the question file video path."""\n') + src
rep("ap.add_argument('--skip_boost'", "ap.add_argument('--no_caps', type=int, default=0); ap.add_argument('--no_hr', type=int, default=0)\nap.add_argument('--skip_boost'")
rep("for _v in vids: assert os.path.exists(f'{CAPD}/{_v}.json'), ('missing captions', _v)", "for _v in ([] if args.no_caps else vids): assert os.path.exists(f'{CAPD}/{_v}.json'), ('missing captions', _v)")
rep("open(f'{INSD}/{v}.json.tmp', 'w'))", "open(f'{INSD}/{RP(v)}.json.tmp', 'w'))")
rep("os.replace(f'{INSD}/{v}.json.tmp', f'{INSD}/{v}.json')", "os.replace(f'{INSD}/{RP(v)}.json.tmp', f'{INSD}/{RP(v)}.json')")
rep("def save_rec(v, IR, t0, nC):", "def RP(v_): return v_.replace('/', '__')\ndef save_rec(v, IR, t0, nC):")
rep("po = f'{INSD}/{vids[iv - 1]}.json'", "po = f'{INSD}/{RP(vids[iv - 1])}.json'")
rep("f'/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data/videos_raw/{v}.mp4'", "byv[v][0]['video']", n=2)
rep("    Rh = json.load(open(f'{HRD}/{v}.json')); assert Rh['video'] == v and Rh.get('capdir', 'lvb_cap_hr') == 'lvb_cap_hr' and Rh['B'] == 2048 and Rh['max_caps'] == 0\n    texts.append(('hr', Rh['multi'], v))\n",
    "    if not args.no_hr:\n        Rh = json.load(open(f'{HRD}/{v}.json')); assert Rh['video'] == v and Rh.get('capdir', 'lvb_cap_hr') == 'lvb_cap_hr' and Rh['B'] == 2048 and Rh['max_caps'] == 0\n        texts.append(('hr', Rh['multi'], v))\n")
rep("script='ovo_stream18'", "script='ovo_stream18o'")
open('ovo_stream18o.py', 'w').write(src); print('ok')

