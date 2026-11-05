exec(open('analyze_budget.py').read().split("conds = sorted")[0])
for w in ['QA-only 16 tokens', 'reconstruction 16 tokens']:
    for b in ['raw 64', 'raw 128', 'raw 192', 'window only']: print(f'{w}: memory minus {b}: {boot(w + ": memory", b)}')
print(f'reconstruction 64 tokens, diverse queries: memory minus raw 256: {boot("reconstruction 64 tokens, diverse queries: memory", "raw 256")}')
