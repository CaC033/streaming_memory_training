
import json, glob, csv, sys
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench'
def load(d): return {json.load(open(f))['qid']: json.load(open(f)) for f in glob.glob(B+'/'+d+'/raw/*.json')}
N=load('results/nonoracle_9b_full'); O=load('results/oracle_9b_full')
Q={}
for l in open(B+'/data/ec_count_q.jsonl'):
    x=json.loads(l); Q[x['qid']]=x
condsO=['C0','C1std','C1','C1m','C2','C3','C4in_qmid_10','C4in_rand_10','C4in_qmidG_10','C4in_qmid_25','C4in_rand_25']
condsN=['C0d_std','C0d_q','C0m','N_thr','N_top','C1noN']
w=csv.writer(sys.stdout)
w.writerow(['qid','video','qtype','gt','duration','intervals','question']+condsO+condsN)
for q in sorted(set(N)&set(O)):
    o=O[q]; n=N[q]; x=Q.get(q,{})
    w.writerow([q,o['video'],o['qtype'],o['gt'],o['duration'],json.dumps(x.get('intervals')),x.get('question','').replace('\n',' ')]+[o.get(c,'') for c in condsO]+[n.get(c,'') for c in condsN])

