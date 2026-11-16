"""Paired LVBench QA pilot of similarity-pooled and random-pooled KV retention."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--qfile", type=Path)
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--recent", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--linear-vision-projection", action="store_true")
    args = parser.parse_args()
    if not (0 < args.recent < args.budget and -1 <= args.threshold <= 1):
        parser.error("Require 0 < recent < budget and threshold in [-1, 1]")
    if args.smoke and "smoke" not in str(args.outdir):
        parser.error("Smoke output directory must contain smoke")
    return args


def retention_schedule(spans, budget, window):
    recent = deque()
    count = 0
    budgets, lengths = [], []
    for start, end in spans:
        recent.append(end - start)
        count += recent[-1]
        while count > window and len(recent) > 1:
            count -= recent.popleft()
        budgets.append(min(end, budget))
        lengths.append(count)
    return budgets, lengths


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from streammem import paths, reading
    from streammem.backbone import DEV, FULL, VTOK, build_gpu, maxpos, model
    from streammem.grouped_retention import PooledRetention
    from streammem.passes import suffix
    from streammem.stores import stream_layers
    from streammem.video import Vid, build_inp, load_questions, qprefix

    if args.linear_vision_projection:
        projection = model.model.visual.patch_embed.proj
        assert projection.kernel_size == projection.stride
        assert projection.padding == (0, 0, 0) and projection.dilation == (1, 1, 1)
        assert projection.groups == 1
        weight = projection.weight.flatten(1)

        def project_patches(patches):
            if tuple(patches.shape[2:]) != projection.kernel_size:
                raise ValueError("Linear projection requires exactly one non-overlapping patch per sample")
            output = torch.nn.functional.linear(patches.flatten(1), weight, projection.bias)
            return output[:, :, None, None, None]

        projection.forward = project_patches
    reading.install()
    q_all = load_questions(args.qfile or paths.LVB_QFILE)
    seeds = json.loads(Path(paths.SEED_INDEX).read_text())
    post = qprefix()[1]
    factors = [2] * (len(FULL) // 2) + [0] * (len(FULL) // 2)
    args.outdir.mkdir(parents=True, exist_ok=True)
    reading_names = ("baseline", "similarity", "random")
    settings = dict(model=paths.MODEL, threshold=args.threshold, budget=args.budget,
                    recent=args.recent, smoke=args.smoke,
                    vision_projection="linear" if args.linear_vision_projection else "conv3d")

    for video in args.videos:
        dest = args.outdir / (video + ".jsonl")
        questions = sorted(i for i, q in q_all.items() if q["video_rel"] == video)
        assert questions, video
        if args.smoke:
            questions = questions[:2]
        if dest.is_file():
            previous = [json.loads(line) for line in dest.read_text().splitlines()]
            if (previous[-1]["settings"] != settings
                    or [row["id"] for row in previous[:-1]] != questions):
                raise ValueError(f"{dest}: existing output has different settings or questions")
            continue
        start = time.monotonic()
        v = Vid(video, q_all, all_frames=True)
        n = v.nC
        state = build_gpu(build_inp(v.arr, list(range(n)), n))
        del v
        vision = {}
        with torch.no_grad():
            for lo in range(0, n, 48):
                hi = min(lo + 48, n)
                features = model.model.get_video_features(
                    state["pv"][state["offs"][lo]:state["offs"][hi]].to(DEV),
                    state["grid"][lo:hi].to(DEV), return_dict=True,
                )
                assert len(features.pooler_output) == hi - lo
                for k, value in enumerate(features.pooler_output, lo):
                    vision[k] = value.to(torch.bfloat16).cpu()
            del features
        # All arms share the same encoded frames and see each chunk in order.
        pos = maxpos(state, n - 1)
        nsched, nr1 = retention_schedule(state["spans"], args.budget, args.recent)
        suffixes = {i: suffix(q_all[i], post) for i in questions}
        scores = {i: {} for i in questions}
        stats = {}
        print(video, "vision prepared", round(time.monotonic() - start, 1), flush=True)
        for name in reading_names:
            arm_start = time.monotonic()
            selector = None if name == "baseline" else PooledRetention(
                state["spans"], state["ids"], VTOK, args.threshold, int(seeds[video]),
                control=name == "random",
            )
            cache, _, budget_stats = stream_layers(
                state, factors, int(seeds[video]), vision, nsched, nr1,
                recent=args.recent, select_old=selector,
            )
            for i, question_suffix in suffixes.items():
                scores[i][name] = reading.read(cache, pos, question_suffix)[0].tolist()
            if selector is not None:
                budget_stats.update(pairs=selector.pairs, head_evictions=selector.head_evictions,
                                    changed_head_evictions=selector.changed_head_evictions)
            stats[name] = dict(budget_stats, seconds=round(time.monotonic() - arm_start, 1))
            print(video, name, stats[name], flush=True)
            del cache
        assert len({x["entries_total"] for x in stats.values()}) == 1
        assert all(x["recent_mismatch"] == 0 for x in stats.values())
        rows = [
            dict(kind="q", video=video, id=i, gt=q_all[i]["gt"], task=q_all[i]["task"], lg=scores[i])
            for i in questions
        ]
        rows.append(dict(kind="video", video=video, nC=n, settings=settings, arms=stats))
        temporary = dest.with_suffix(".jsonl.tmp")
        with temporary.open("w") as target:
            for row in rows:
                target.write(json.dumps(row) + "\n")
        os.replace(temporary, dest)
        del state, vision


if __name__ == "__main__":
    main()
