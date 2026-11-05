
p = 'stream4.py'; s = open(p).read()
old_fn = """def evict(cache, S, kept):
    # keep prefix [0, P) and the token spans of the chunks in `kept`
    idx = [torch.arange(0, S['P'], device=DEV)]; off = S['P']
    for k, n in kept: idx.append(torch.arange(off, off + n, device=DEV)); off += n
    return idx"""
new_fn = """def evict(cur, keep_ids, P):
    # cache layout is [prefix 0..P) + chunks in `cur` (in order); keep the prefix and chunks whose id is in keep_ids
    idx = [torch.arange(0, P, device=DEV)]; off = P
    for k, n in cur:
        if k in keep_ids: idx.append(torch.arange(off, off + n, device=DEV))
        off += n
    return idx"""
assert old_fn in s; s = s.replace(old_fn, new_fn)
old_call = """        if len(kept) > K:
            kept = kept[-K:]; idx = torch.cat(evict(cB, S, kept))
            for li in FULL:
                L = cB.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]"""
new_call = """        if len(kept) > K:
            cur = kept; kept = kept[-K:]; idx = torch.cat(evict(cur, {kk for kk, _ in kept}, S['P']))
            for li in FULL:
                L = cB.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]
            assert cB.get_seq_length() == S['P'] + sum(n for _, n in kept), (cB.get_seq_length(), S['P'], kept)"""
assert old_call in s; s = s.replace(old_call, new_call)
open(p, 'w').write(s); print('patched')

