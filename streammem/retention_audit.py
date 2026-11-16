"""Shadow retention comparison on the exact candidates and scores seen by B1."""

from bisect import bisect_right
from collections import Counter
from math import ceil
from operator import itemgetter
import random

import torch
import torch.nn.functional as F


def _compare(pairs, scores, baseline, cap):
    """Return the counterfactual retained positions and fully rescued pairs."""
    pooled_scores = dict(enumerate(scores))
    groups = {}
    for first, second in pairs:
        representative, discarded = sorted(
            (first, second), key=lambda index: (-scores[index], index not in baseline, index)
        )
        pooled_scores[representative] += pooled_scores.pop(discarded)
        groups[representative] = (first, second)
    kept = set(sorted(
        pooled_scores,
        key=lambda index: (-pooled_scores[index], index not in baseline, index),
    )[:cap])
    rescued = [
        representative for representative, group in groups.items()
        if representative in kept and baseline.isdisjoint(group)
    ]
    return kept, rescued


class RetentionAudit:
    """Audit every Nth positive-capacity eviction in one layer and KV head zero."""

    def __init__(self, spans, ids, visual_id, layer, every, threshold, seed):
        self.spans = spans
        self.ids = ids
        self.visual_id = visual_id
        self.layer = layer
        self.every = max(every, ceil(len(spans) / 128))
        self.threshold = threshold
        self.random = random.Random(seed)
        self.evictions = 0
        self.rows = []

    def __call__(self, chunk, layer, tokens, scores, keys, retained):
        if layer != self.layer or retained.shape[1] == 0:
            return
        self.evictions += 1
        if (self.evictions - 1) % self.every:
            return

        tokens = tokens[0]
        latest = bisect_right(self.spans, int(tokens[-1]), key=itemgetter(0)) - 1
        start = self.spans[latest][0]
        previous = self.spans[max(0, latest - 1)][0]
        visual = self.ids[tokens] == self.visual_id
        earlier = ((tokens >= previous) & (tokens < start) & visual).nonzero(as_tuple=True)[0]
        later = ((tokens >= start) & visual).nonzero(as_tuple=True)[0]
        pairs = []
        if earlier.numel() and later.numel():
            vectors = keys[0, 0]
            similarities = F.normalize(vectors[earlier].float(), dim=-1) @ F.normalize(
                vectors[later].float(), dim=-1
            ).T
            best_similarity, best_later = similarities.max(dim=1)
            best_earlier = similarities.argmax(dim=0)
            matches = (best_similarity >= self.threshold) & (
                best_earlier[best_later] == torch.arange(len(earlier), device=tokens.device)
            )
            pairs = list(zip(earlier[matches].tolist(), later[best_later[matches]].tolist()))

        control = list(zip(
            self.random.sample(earlier.tolist(), len(pairs)),
            self.random.sample(later.tolist(), len(pairs)),
        ))
        baseline = set(retained[0].tolist())
        scores = scores[0].tolist()
        row = {
            "at_chunk": chunk,
            "candidate_chunks": [max(0, latest - 1), latest],
            "candidates": len(scores),
            "capacity": len(baseline),
            "earlier_visual_candidates": len(earlier),
            "later_visual_candidates": len(later),
            "pairs": len(pairs),
            "control_overlapping_pairs": len(set(pairs) & set(control)),
        }
        first_later = int(later[0]) if later.numel() else len(scores)
        for name, matching in (("similarity", pairs), ("random", control)):
            kept, rescued = _compare(matching, scores, baseline, len(baseline))
            row[name] = {
                "rescued_pairs": len(rescued),
                "insertions": len(kept - baseline),
                "evicted_positions": len(baseline - kept),
                "rescued_representatives_by_chunk": dict(Counter(
                    latest if index >= first_later else latest - 1 for index in rescued
                )),
            }
        self.rows.append(row)
