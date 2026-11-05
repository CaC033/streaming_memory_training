
import os, json, glob, collections, gzip, sys
B="/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results"
dirs=["lvb_main","lvb_topup","lvb16k","lvb_abl","lvb_unfreeze","lvb_s18","lvb_stateswap","lvb_kvcodec","lvb_sem","r20","r21","r22","lvb_s17","lvb_rec12"]
out=collections.OrderedDict(); info=collections.Counter()
for d in dirs:
    for f in sorted(glob.glob(f"{B}/{d}/**/*.jsonl", recursive=True)):
        if not os.path.isfile(f): continue
        base=os.path.basename(f)
        if d in ("r20","r21","r22") and not base.startswith("lvb"): continue
        stem=base.rsplit("_p",1)[0] if "_p" in base else base[:-6]
        stem=stem.replace("_qwx","").replace("_p0rest","")
        grp="lvb_main+topup" if d in ("lvb_main","lvb_topup") else d
        for line in open(f):
            try: r=json.loads(line)
            except: continue
            if r.get("kind","q")!="q" or "correct" not in r: continue
            key=(grp, stem if d not in ("lvb_main","lvb_topup") else stem, str(r.get("reading","")))
            out.setdefault(key,{})[r["id"]]=int(bool(r["correct"]))
with gzip.open(sys.argv[1],"wt") as g:
    for (d,s,rd),m in out.items():
        for i,c in m.items(): g.write(f"{d}\t{s}\t{rd}\t{i}\t{c}\n")
for (d,s,rd),m in out.items(): print(d,s,rd,len(m),round(100*sum(m.values())/len(m),2))

