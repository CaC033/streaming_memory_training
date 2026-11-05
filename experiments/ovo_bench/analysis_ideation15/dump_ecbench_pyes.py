
import json, glob, csv, sys, ast
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench'
w=csv.writer(sys.stdout); w.writerow(['qid','video','gt','n_segments','E','p_yes'])
for f in sorted(glob.glob(B+'/results/nonoracle_9b_full/raw/*.json')):
    d=json.load(open(f))
    try: p=ast.literal_eval(d['p_yes']) if isinstance(d['p_yes'],str) else d['p_yes']
    except Exception: continue
    w.writerow([d['qid'],d['video'],d['gt'],d.get('n_segments',''),d.get('E',''),json.dumps(p)])

