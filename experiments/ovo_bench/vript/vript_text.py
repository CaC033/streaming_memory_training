"""ovo-104 target text: proportional truncation so that every Vript clip (scene) overlapping a segment keeps its opening sentences.
If the clips' captions together exceed the budget, clip i gets floor(budget * n_i / total) tokens (n_i = its token count): whole sentences
from its start while they fit, otherwise the first a_i tokens of its first sentence. Pieces are joined in time order with a space."""
import re
SENT = re.compile(r'(?<=[.!?])\s+')
def prop_trunc(tok, texts, budget=200):
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts: return ''
    n = [len(tok.encode(t, add_special_tokens=False)) for t in texts]; tot = sum(n)
    if tot <= budget: return ' '.join(texts)
    out = []
    for t, ni in zip(texts, n):
        a = budget * ni // tot
        if a <= 0: continue
        piece, used = [], 0
        for s in SENT.split(t):
            k = len(tok.encode((' ' if piece else '') + s, add_special_tokens=False))
            if used + k > a: break
            piece.append(s); used += k
        if not piece: piece = [tok.decode(tok.encode(t, add_special_tokens=False)[:a])]
        out.append(' '.join(piece))
    return ' '.join(out)
