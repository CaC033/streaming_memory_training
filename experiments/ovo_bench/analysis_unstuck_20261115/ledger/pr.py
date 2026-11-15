
import json
rows=json.load(open('ledger_rows.json'))
for r in rows:
    print(r['id'],'| MR:',r['main_result'][:430].replace('\n',' '),'| CTRL:',r['control_other'][:120].replace('\n',' '),'| NOTES:',r['notes'][:160].replace('\n',' '))

