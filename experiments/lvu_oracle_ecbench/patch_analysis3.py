
s = open('analyze_oracle_q35.py').read()
s = s.replace("A = {'Qwen3-VL-8B': load('results/pilot_v3'), 'Qwen3.5-35B-A3B': load('results/oracle_q35')}",
              "A = {'Qwen3-VL-8B': load('results/pilot_v3'), 'Qwen3.5-9B': load('results/oracle_q35_9b'), 'Qwen3.5-35B-A3B': load('results/oracle_q35')}")
s = s.replace("common = sorted(set(A['Qwen3-VL-8B']) & set(A['Qwen3.5-35B-A3B']))", "common = sorted(set.intersection(*[set(v) for v in A.values()]))")
s = s.replace("for q in common: assert A['Qwen3-VL-8B'][q]['S'] == A['Qwen3.5-35B-A3B'][q]['S'], q",
              "for q in common:\n    for m in A: assert A[m][q]['S'] == A['Qwen3-VL-8B'][q]['S'], (m, q)")
old = """for c, desc in COND[:-1]:
    mu, lo, hi = boot(err[('Qwen3.5-35B-A3B', c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'35B minus 8B: {desc}', diff=mu, lo=lo, hi=hi))"""
new = """for mm in ['Qwen3.5-9B', 'Qwen3.5-35B-A3B']:
    for c, desc in COND[:-1]:
        mu, lo, hi = boot(err[(mm, c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'{mm} minus Qwen3-VL-8B: {desc}', diff=mu, lo=lo, hi=hi))"""
assert old in s; s = s.replace(old, new)
s = s.replace('compare_oracle_', 'compare3_oracle_').replace('per_question_oracle.csv', 'per_question3_oracle.csv')
assert "'Qwen3.5-9B'" in s and 'set.intersection' in s
open('analyze_oracle_3models.py', 'w').write(s)
t = open('analyze_q35.py').read()
t = t.replace("A = {'Qwen3-VL-8B': load('results/nonoracle_v1'), 'Qwen3.5-35B-A3B': load('results/nonoracle_q35')}",
              "A = {'Qwen3-VL-8B': load('results/nonoracle_v1'), 'Qwen3.5-9B': load('results/nonoracle_q35_9b'), 'Qwen3.5-35B-A3B': load('results/nonoracle_q35')}")
t = t.replace("common = sorted(set(A['Qwen3-VL-8B']) & set(A['Qwen3.5-35B-A3B']))", "common = sorted(set.intersection(*[set(v) for v in A.values()]))")
old = """for c, desc in COND[:-1]:
    mu, lo, hi = boot(err[('Qwen3.5-35B-A3B', c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'35B minus 8B: {desc}', diff=round(mu, 2), lo=round(lo, 2), hi=round(hi, 2)))"""
new = """for mm in ['Qwen3.5-9B', 'Qwen3.5-35B-A3B']:
    for c, desc in COND[:-1]:
        mu, lo, hi = boot(err[(mm, c)] - err[('Qwen3-VL-8B', c)]); pairs.append(dict(comparison=f'{mm} minus Qwen3-VL-8B: {desc}', diff=round(mu, 2), lo=round(lo, 2), hi=round(hi, 2)))"""
assert old in t; t = t.replace(old, new)
t = t.replace("results/nonoracle_q35/compare_", "results/nonoracle_q35/compare3_").replace("results/nonoracle_q35/per_question.csv", "results/nonoracle_q35/per_question3.csv")
assert "'Qwen3.5-9B'" in t
open('analyze_nonoracle_3models.py', 'w').write(t)
print('patched ok')

