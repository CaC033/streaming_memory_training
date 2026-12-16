"""ovo-161 snapshots (2026-12-16, Bryan: keep the end-of-video memory so question-stage changes need no re-stream).

One file per (video, stream): results/r161/snap/<video>/<stream>.pt, written right after the stream ends and before any question is read.
It holds every tensor of every cache layer (full-attention keys/values = prompt prefix + stored entries + recent window; Gated DeltaNet
recurrent and conv states) plus the bookkeeping a question-stage experiment needs (token ids, chunk and position of each kept entry,
retention scores, mp = last position used, so question token i sits at position mp + 1 + i).

Loading (no video, no stream):  cache, meta = load_snap(path, lm, pq, DEV)  -> answer with the usual qpass / rd(cache, meta['mp'], sid).
The cache object is rebuilt from a 1-token forward of the prompt prefix (right layer classes), then every saved attribute is put back."""
import torch

def _layer_state(L):
    out = {}
    for k, v in vars(L).items():
        if torch.is_tensor(v): out[k] = v.detach().to('cpu', copy=True)
        elif v is None or isinstance(v, (bool, int, float, str)): out[k] = v
    return out

def save_snap(path, cache, meta):
    import os
    d = dict(layers=[_layer_state(L) for L in cache.layers], layer_types=[type(L).__name__ for L in cache.layers], meta=meta)
    torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)

@torch.no_grad()
def load_snap(path, lm, pq, DEV):
    d = torch.load(path, map_location='cpu', weights_only=False)
    c = lm(input_ids=pq[None, :1], position_ids=torch.zeros(3, 1, 1, dtype=torch.long, device=DEV), use_cache=True).past_key_values
    assert [type(L).__name__ for L in c.layers] == d['layer_types'], ('layer types', d['layer_types'])
    for L, st in zip(c.layers, d['layers']):
        for k, v in st.items(): setattr(L, k, v.to(DEV) if torch.is_tensor(v) else v)
    return c, d['meta']
