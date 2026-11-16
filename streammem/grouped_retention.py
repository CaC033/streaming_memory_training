"""Experimental per-head ranking of disjoint adjacent-chunk KV pairs."""

import random

import torch

from .retention_audit import adjacent_visual_candidates, mutual_pairs, random_pairs


def select_pooled(scores, pairs, baseline):
    """Keep the same number of slots and carry merged scores only after evicting a member."""
    if pairs.numel() == 0:
        return baseline, scores[baseline]
    first, second = pairs.T
    first_wins = scores[first] >= scores[second]
    representative = torch.where(first_wins, first, second)
    duplicate = torch.where(first_wins, second, first)

    rank = scores.clone()
    rank[representative] += scores[duplicate]
    rank[duplicate] = -torch.inf
    core = min(len(baseline), len(rank) - len(pairs))
    kept = rank.topk(core).indices
    if core < len(baseline):
        filler = duplicate[scores[duplicate].topk(len(baseline) - core).indices]
        kept = torch.cat((kept, filler))
    kept = kept.sort().values

    survives = torch.zeros_like(scores, dtype=torch.bool)
    survives[kept] = True
    removed = ~survives[duplicate]
    updated = scores.clone()
    updated[representative[removed]] = rank[representative[removed]]
    return kept, updated[kept]


class PooledRetention:
    def __init__(self, spans, ids, visual_id, threshold, seed, control=False):
        self.spans = spans
        self.ids = ids
        self.visual_id = visual_id
        self.threshold = threshold
        self.rng = random.Random(seed)
        self.control = control
        self.pairs = 0
        self.head_evictions = 0
        self.changed_head_evictions = 0

    def __call__(self, tokens, scores, keys, baseline):
        kept_columns, kept_scores = [], []
        for head, head_tokens in enumerate(tokens):
            _, earlier, later = adjacent_visual_candidates(
                self.spans, self.ids, self.visual_id, head_tokens,
            )
            pairs = mutual_pairs(keys[0, head], earlier, later, self.threshold)
            self.pairs += len(pairs)
            self.head_evictions += 1
            if self.control:
                pairs = random_pairs(earlier, later, len(pairs), self.rng)
            kept, new_scores = select_pooled(scores[head], pairs, baseline[head])
            self.changed_head_evictions += int(not torch.equal(kept, baseline[head]))
            kept_columns.append(kept)
            kept_scores.append(new_scores)
        return torch.stack(kept_columns), torch.stack(kept_scores)
