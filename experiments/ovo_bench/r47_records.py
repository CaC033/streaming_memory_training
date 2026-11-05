import csv, json, shutil, os
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
row = json.load(open(E + '/ovo_bench/results/r47/_ledger_row.json'))
hdr = next(csv.reader(open(E + '/ledger.csv')))
assert set(hdr) == set(row), set(hdr) ^ set(row)
ids = [r['id'] for r in csv.DictReader(open(E + '/ledger.csv'))]; assert 'ovo-47' not in ids and ids[-1] == 'ovo-46', ids[-1]
assert os.path.exists(E + '/' + row['report_file'])
for src, dst in (('ledger.csv', 'ledger_backup_20261103_before_ovo47.csv'), ('superseded.md', 'superseded_backup_20261103_before_ovo47.md')):
    assert not os.path.exists(E + '/' + dst); shutil.copy2(E + '/' + src, E + '/' + dst)
raw = open(E + '/ledger.csv', 'rb').read(); assert raw.endswith(b'\n')
with open(E + '/ledger.csv', 'a', newline='') as f: csv.DictWriter(f, fieldnames=hdr).writerow(row)
add = open(E + '/ovo_bench/results/r47/_superseded_add.md').read()
s = open(E + '/superseded.md').read(); assert '2026-11-03 ovo-46' not in s
with open(E + '/superseded.md', 'a') as f: f.write(('' if s.endswith('\n') else '\n') + add)
print('appended ledger row', len(ids) + 1, 'and superseded entry')
