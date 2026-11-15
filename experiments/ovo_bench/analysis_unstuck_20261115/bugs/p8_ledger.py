
import csv
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows = list(csv.DictReader(open(f'{E}/ledger.csv'))); print('columns', list(rows[0].keys()))
for r in rows:
    i = r.get('id', '')
    if i in ('ovo-104', 'ovo-116', 'ovo-117', 'ovo-118', 'ovo-119', 'ovo-120', 'ovo-121', 'ovo-122', 'ovo-123', 'ovo-124'):
        print('==', i, '| gpu_h', r.get('gpu_hours'), '| bar_met', r.get('bar_met'), '| verdict', (r.get('verdict') or '')[:60]); print('   ', (r.get('conclusion') or r.get('summary') or r.get('result') or '')[:520])
