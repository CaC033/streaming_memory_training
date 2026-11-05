
import json, glob, collections, random, re
R = "/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/"
L = collections.defaultdict(dict); task = {}; vid = {}
for f in sorted(glob.glob(R + "results/lvb_s17/kf4_p*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "q": L[r["reading"]][r["id"]] = r["correct"]; task[r["id"]] = r["task"]; vid[r["id"]] = r["video"]
QT = {json.loads(l)['id']: json.loads(l)['question'] for l in open(R + 'data/lvb_full_stream.jsonl')}
AGG = {"event understanding", "temporal grounding", "summarization"}
AGG_RE=re.compile(r"(what happen|what (is|was) the video about|summar|main (idea|content|topic)|overall|before|after|first|then|finally|during|from \d{1,2}:\d{2}|\d{1,2}:\d{2}\s*-\s*\d{1,2}:\d{2}|what (do|does|did|are|is|was|were) .{0,40}(do|doing)\b|sequence|order|process|steps?\b|event)",re.I)
DET_RE=re.compile(r"^(who|how many|what colou?r|what is the name|what's the name|which (brand|color|colour|number|team|player|country|year)|what (number|time|year|brand|score))",re.I)
rule = lambda i: bool(AGG_RE.search(QT[i].strip())) and not DET_RE.search(QT[i].strip())
ids = sorted(L["main"])
def boot(d):
    byv = collections.defaultdict(list)
    for i in ids: byv[vid[i]].append(d[i])
    vs = sorted(byv); rng = random.Random(0); out = []
    for _ in range(2000):
        s = [byv[rng.choice(vs)] for _ in vs]; out.append(100 * sum(sum(x) for x in s) / sum(len(x) for x in s))
    out.sort(); return "%+.1f [%+.1f, %+.1f]" % (100 * sum(d.values()) / len(ids), out[50], out[1949])
for o in ["rec", "rec_m", "hr_m"]:
    ty = {i: (L[o][i] if task[i] in AGG else L["main"][i]) - L["main"][i] for i in ids}
    ru = {i: (L[o][i] if rule(i) else L["main"][i]) - L["main"][i] for i in ids}
    print(o, "type labels", boot(ty), "| keyword rule", boot(ru))

