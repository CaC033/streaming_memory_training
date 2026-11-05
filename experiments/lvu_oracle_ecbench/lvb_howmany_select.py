import json, re
Q = [json.loads(l) for l in open('data/lvb_mcq76.jsonl')]
sel = [q for q in Q if re.search(r'\bhow many\b', q['question'].split('\n')[0], re.I)]
json.dump(sel, open('data/lvb_howmany.json', 'w')); print('selected', len(sel))
