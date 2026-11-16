"""CPU smoke check of grouping schedules with synthetic later-use scores.

One layer and KV head, with exact key identities standing in for the similarity
test. The model's cache and the LVBench evaluator are not used here.
"""

from dataclasses import dataclass, replace
from math import isclose


@dataclass(frozen=True)
class Entry:
    token: str
    key: str
    chunk: int
    score: float
    individual_score: float
    count: int = 1


def token(name, key, chunk, score):
    return Entry(name, key, chunk, score, score)


def pool_adjacent(entries):
    groups = []
    for entry in sorted(entries, key=lambda item: (item.chunk, item.token)):
        match = next(
            (index for index, group in enumerate(groups)
             if group.key == entry.key and group.chunk + 1 == entry.chunk),
            None,
        )
        if match is None:
            groups.append(entry)
            continue
        group = groups[match]
        representative = min(
            (group, entry), key=lambda item: (-item.individual_score, item.token)
        )
        groups[match] = replace(
            representative,
            chunk=entry.chunk,
            score=group.score + entry.score,
            count=group.count + entry.count,
        )
    return groups


def admit(old, outgoing, capacity, schedule):
    candidates = [*old, *outgoing]
    if schedule == "exit" or (schedule == "pressure" and len(candidates) > capacity):
        candidates = pool_adjacent(candidates)
    return sorted(candidates, key=lambda item: (-item.score, item.token))[:capacity]


def run_trace(chunks, capacity, schedule):
    old = []
    for outgoing in chunks:
        old = admit(old, outgoing, capacity, schedule)
    return old


def kept(entries):
    return [entry.token for entry in entries]


def main():
    chunks = [
        [token("a0", "object", 0, 0.03), token("b0", "brief-one", 0, 0.05)],
        [token("a1", "object", 1, 0.03), token("b1", "brief-two", 1, 0.05)],
    ]
    baseline = run_trace(chunks, 2, "baseline")
    pressure = run_trace(chunks, 2, "pressure")
    exit_ = run_trace(chunks, 2, "exit")
    assert kept(baseline) == ["b0", "b1"]
    assert pressure == exit_
    assert kept(exit_) == ["a0", "b0"]
    assert exit_[0].count == 2 and isclose(exit_[0].score, 0.06)

    singleton_chunks = [
        [replace(entry, key=entry.token) for entry in chunk] for chunk in chunks
    ]
    singleton_baseline = run_trace(singleton_chunks, 2, "baseline")
    for schedule in ("pressure", "exit"):
        assert run_trace(singleton_chunks, 2, schedule) == singleton_baseline

    # Preserve the number of pairs and their temporal distance while joining
    # different content. Only the grouping assignment changes.
    permuted_chunks = [
        chunks[0],
        [replace(chunks[1][0], key="unmatched"), replace(chunks[1][1], key="object")],
    ]
    control = run_trace(permuted_chunks, 2, "exit")
    assert kept(control) == ["b1", "b0"]
    assert [entry.count for entry in control] == [2, 1]
    print("Fragmented score: B1 drops both copies. Similarity pooling saves a0.")
    print("Fixed scores: pressure and exit keep the same entries after eviction.")
    print("Matched cross-chunk reassignment: the repeated object is not retained.")

    # While there is space, pressure keeps both copies and exit compacts them.
    # A later query sees equal logits for each old KV, its own recent candidate
    # d, and the prefix, so d receives 1 / (number of old KVs + 2).
    duplicates = [
        [token("a0", "object", 0, 0.14)],
        [token("a1", "object", 1, 0.14)],
    ]
    late_old = run_trace(duplicates, 2, "pressure")
    early_old = run_trace(duplicates, 2, "exit")
    assert kept(late_old) == ["a0", "a1"] and kept(early_old) == ["a0"]

    fixed_outgoing = [token("d", "new", 2, 0.25), token("e", "other", 2, 0.40)]
    assert admit(late_old, fixed_outgoing, 2, "pressure") == admit(
        early_old, fixed_outgoing, 2, "exit"
    )

    def next_step(old, schedule, count_weighted=False):
        old_mass = sum(entry.count for entry in old) if count_weighted else len(old)
        score = 1 / (old_mass + 2)
        outgoing = [token("d", "new", 2, score), token("e", "other", 2, 0.40)]
        return score, kept(admit(old, outgoing, 2, schedule))

    late_score, late_kept = next_step(late_old, "pressure")
    early_score, early_kept = next_step(early_old, "exit")
    weighted_score, weighted_kept = next_step(early_old, "exit", count_weighted=True)
    assert isclose(late_score, 0.25) and isclose(early_score, 1 / 3)
    assert late_kept == ["e", "a0"] and early_kept == ["e", "d"]
    assert weighted_score == late_score and weighted_kept == late_kept
    print("Live score example: earlier replacement raises d from 0.25 to 0.333.")
    print("The retained entries change. Exact-duplicate count weighting restores the late decision.")


def check_shadow_audit():
    import torch

    from streammem.retention_audit import RetentionAudit, _compare

    scores = torch.tensor([[0.03, 0.05, 0.03, 0.05]])
    tokens = torch.tensor([[0, 1, 2, 3]])
    keys = torch.tensor([[[[1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 0., 1.]]]])
    kept = scores.topk(2, dim=1).indices.sort(1).values
    audit = RetentionAudit(
        [(0, 2), (2, 4)], torch.ones(4, dtype=torch.long),
        visual_id=1, layer=3, every=2, threshold=0.9, seed=0,
    )

    args = tokens, scores, keys, kept
    before = [value.clone() for value in args]
    rng = torch.random.get_rng_state()
    audit(0, 7, *args)
    for chunk in range(6):
        audit(chunk, 3, *args)

    assert [row["at_chunk"] for row in audit.rows] == [0, 2, 4]
    assert audit.evictions == 6
    first = audit.rows[0]
    assert first["pairs"] == 1
    assert first["similarity"]["rescued_representatives_by_chunk"] == {0: 1}
    assert first["random"]["rescued_pairs"] == 0
    assert all(torch.equal(value, original) for value, original in zip(args, before))
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert _compare([], [0.1, 0.1, 0.1], {2}, 1) == ({2}, [])
    print("Shadow audit: passed score rescue, matched control, sampling, RNG and tie checks.")


if __name__ == "__main__":
    main()
    check_shadow_audit()
