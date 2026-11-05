import json, os
for i in range(8):
    v = json.load(open(f'data/parts/lvb768_part_{i}.json')); d = sum(os.path.exists(f'results/lvb768_9b/{x}.json') for x in v); print(i, d, '/', len(v))
