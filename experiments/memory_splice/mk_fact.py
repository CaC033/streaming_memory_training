src = open('lvb_reenc.py').read()
a = src.index("            r['res']['window only'] = ask(S, cache, None, mp, q)")
b = src.index("            for e in ev: S['VC'].pop(e, None)")
new = '''            kv = [(torch.cat([cpu_kv[e][i][0] for e in ev], 2).to(DEV), torch.cat([cpu_kv[e][i][1] for e in ev], 2).to(DEV)) for i in range(len(FULL))]
            r['res']['1 whole-video state + window + stored evidence KV'] = ask(S, cache, kv, mp, q); del kv
            a_first = S['spans'][ev[0]][0]; p_last = maxpos(S, ev[-1])
            c3 = copy.deepcopy(c0)
            for e in ev: c3 = fwd_pos(S, S['spans'][e][0], S['spans'][e][1], c3, [e], 0)
            clean = [(c3.layers[li].keys[:, :, P:].clone(), c3.layers[li].values[:, :, P:].clone()) for li in FULL]
            r['n_ev_tokens'] = int(clean[0][0].shape[2])
            cc = copy.deepcopy(c3); set_state(cc, state_of(cache))
            r['res']['C whole-video state + no window + clean evidence KV'] = score(S, cc, p_last, q); del cc
            r['res']['3 fresh state + no window + clean evidence KV'] = score(S, c3, p_last, q); del c3
            r['res']['A whole-video state + window + clean evidence KV'] = ask(S, cache, clean, mp, q)
            cb = copy.deepcopy(cache); set_state(cb, st0)
            r['res']['B fresh state + window + clean evidence KV'] = ask(S, cb, clean, mp, q); del cb
            if donor is not None:
                cd = copy.deepcopy(cache); set_state(cd, donor)
                r['res']['D other-video state + window + clean evidence KV'] = ask(S, cd, clean, mp, q); del cd
            del clean
'''
src = src[:a] + new + src[b:]
helpers = '''
def state_of(cache, cpu=False):
    return {i: ((L.recurrent_states.cpu() if cpu else L.recurrent_states).clone(), (L.conv_states.cpu() if cpu else L.conv_states).clone()) for i, L in enumerate(cache.layers) if i not in FULL}
def set_state(cache, st):
    for i, (rs, cs) in st.items():
        L = cache.layers[i]; L.recurrent_states = rs.to(DEV).clone(); L.conv_states = cs.to(DEV).clone()
donor = None
for v in vids:'''
src = src.replace("\nfor v in vids:", helpers, 1)
src = src.replace("        mp = maxpos(S, nC - 1); t2 = time.time()", "        mp = maxpos(S, nC - 1); t2 = time.time(); st0 = state_of(c0)")
src = src.replace("    del cache, cpu_kv, S; torch.cuda.empty_cache()", "    donor = state_of(cache, cpu=True); donor_v = v\n    del cache, cpu_kv, S; torch.cuda.empty_cache()")
doc_old = src[:src.index('import os')]
src = src.replace(doc_old, '''"""LVBench mechanism factorial (offline; annotated evidence; NOT a streaming method). Same stream and questions as lvb_reenc.py
(974 q, evidence <= 600 s fully evicted). Clean evidence KV = evidence chunks re-fed from the prompt-only state, original positions.
Cells: 1 whole state + window + stored KV (replicate 0.619); 3 fresh state + no window + clean KV (replicate 0.672);
A whole state + window + clean KV; B fresh state + window + clean KV; C whole state + no window + clean KV;
D previous video's final state + window + clean KV (state swap control).
Pre-registered: window-confound: if B < 3 - 0.03 (CI excl. 0) the gain needs window removal. Storyline (encode clean, answer with whole state):
kill if A - 3 < +0.01 or CI upper < +0.02, or A - 1 < +0.03. State content: if A - D < 0.01, the state is calibration, not content."""
''')
open('lvb_fact.py', 'w').write(src)
print('ok', 'donor' in src, src.count('set_state('))
