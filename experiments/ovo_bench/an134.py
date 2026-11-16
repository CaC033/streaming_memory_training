"""Validate the paired three-video Qwen2B grouping pilot and summarize its outputs."""
import collections,csv,json,math
from pathlib import Path
base=Path("experiments/ovo_bench/results/r134")
arms=("baseline","similarity","random")
ids=("iA_69g87Ilw","2sriHX3PbXw","gbDR39yIs3Y")
meta=collections.defaultdict(dict)
for line in Path("tasks/T001_data/lvb_full_stream.jsonl").open():
    q=json.loads(line)
    if q["video_rel"] in ids:
        meta[q["video_rel"]][q["id"]]=q
totals=collections.Counter()
comparisons=(("similarity","baseline"),("random","baseline"),("similarity","random"))
pairs={m:[0,0] for m in comparisons}
details=[]
perq=[]
for path in sorted((base/"qa131_layout_full").glob("*.jsonl")):
    video=path.stem
    assert video in ids
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    record=rows.pop()
    assert record["kind"]=="video" and record["video"]==video
    expected=meta[video]
    assert len(rows)==len(expected) and {r["id"] for r in rows}==expected.keys()
    assert record["nC"]==max(math.floor(float(q["realtime"])+.5+1e-6) for q in expected.values())
    config=record["settings"]
    assert config["budget"]==8192 and config["recent"]==1024 and config["threshold"]==.70 and not config["smoke"]
    assert config["vision_projection"]=="conv3d_channels_last"
    stats=record["arms"]
    assert len({arm["entries_total"] for arm in stats.values()})==1
    assert all(x["entries_total"]<=8192*6 and not x["recent_mismatch"] for x in stats.values())
    counts=collections.Counter()
    for q in rows:
        orig=expected[q["id"]]
        assert q["kind"]=="q" and q["video"]==video and q["gt"]==orig["gt"] and q["task"]==orig["task"]
        assert set(q["lg"])==set(arms)
        row={k:q[k] for k in ("video","id","task","gt")}
        res={}
        for a in arms:
            v=q["lg"][a]
            assert len(v)==4 and all(map(math.isfinite,v))
            pred=max(range(4),key=v.__getitem__)
            res[a]=int(pred==q["gt"])
            counts[a]+=res[a]
            row[f"pred_{a}"]=pred
            row[f"right_{a}"]=res[a]
        perq.append(row)
        for left,right in comparisons:
            pairs[left,right][0]+=res[left]>res[right]
            pairs[left,right][1]+=res[left]<res[right]
    totals.update(counts)
    details.append({"video":video,"questions":len(rows),"correct":dict(counts),"retention":stats})
out={"videos":details,"questions":len(perq),"correct":dict(totals),"flips":{
    f"{l}_vs_{r}":{"gains":n[0],"losses":n[1],"net":n[0]-n[1]} for (l,r),n in pairs.items()}}
if perq:
    (base/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    with (base/"per_question.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,perq[0].keys()); w.writeheader(); w.writerows(perq)
print(json.dumps({**out,"videos":[{k:v for k,v in x.items() if k!="retention"} for x in details]},indent=2))
