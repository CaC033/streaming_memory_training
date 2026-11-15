
import json, re, statistics as st
p = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/vript/streams.json'
d = json.load(open(p))
o = d[0]
print('text[0] type', type(o['text'][0]).__name__, '|', str(o['text'][0])[:400])
print('clips[0]', str(o['clips'][0])[:200], '| ntok[0]', o['ntok'][0])
ns, nw, nt, n = [], [], [], 0
for o in d:
    if o.get('split') != 'train': continue
    for t, k in zip(o['text'], o['ntok']):
        if isinstance(t, list): t = ' '.join(map(str, t))
        if not t: continue
        s = [x for x in re.split(r'(?<=[.!?])\s+', t.strip()) if len(x.split()) >= 3]
        ns.append(len(s)); nw.append(len(t.split())); nt.append(k if isinstance(k, (int, float)) else 0); n += 1
print('train streams', sum(1 for o in d if o.get('split') == 'train'), 'train 30-s segments with description', n)
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
print('sentences per description: p10 %d median %d p90 %d mean %.2f' % (q(ns, .1), q(ns, .5), q(ns, .9), st.mean(ns)))
print('share with >=4 sentences %.3f, >=8 sentences %.3f, exactly 1 sentence %.3f' % (sum(x >= 4 for x in ns)/n, sum(x >= 8 for x in ns)/n, sum(x == 1 for x in ns)/n))
print('words per description: median %d mean %.1f; stored ntok median %s' % (q(nw, .5), st.mean(nw), q(nt, .5)))

