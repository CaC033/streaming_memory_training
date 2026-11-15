"""Restore T001's answer cache by removing the question suffix from each layer."""

import torch
from transformers.cache_utils import DynamicLayer

from m90lib import DEV, EMB, FULL, NL8, TRN, lin_states, lm, lscore5, set_lin


def qpass(cache, mp, sid, lens=True, scorer=None):
    # The dynamic KV cache appends with torch.cat. Saving the old tensor would
    # retain a second copy of the entire prefix while the question is answered.
    attention_layers = [cache.layers[layer] for layer in FULL]
    if any(type(layer) is not DynamicLayer for layer in attention_layers):
        raise TypeError("Answer cache trimming requires append-only DynamicLayer entries")
    lengths = [layer.keys.shape[2] for layer in attention_layers]
    recurrent_state = lin_states(cache)
    TRN['on'] = True
    TRN['calls'] = 0
    try:
        length = len(sid)
        embeddings = EMB(sid[None])
        positions = (mp + 1 + torch.arange(length, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=embeddings, position_ids=positions, past_key_values=cache,
                 use_cache=True, output_hidden_states=lens)
        assert TRN['calls'] == NL8, TRN['calls']
        scores = (scorer or lscore5)(out.last_hidden_state[0, -1])
        hidden = torch.stack([out.hidden_states[layer + 1][0] for layer in FULL]) if lens else None
    finally:
        TRN['on'] = False
        TRN['bias'] = {}
        for layer, length in zip(attention_layers, lengths):
            layer.crop(length)
        set_lin(cache, recurrent_state)
    return scores, hidden
