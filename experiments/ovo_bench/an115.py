"""T001 (ovo-115): validate paired LVBench outputs and compare model sizes."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

DATA = Path(__file__).resolve().parents[2] / 'tasks/T001_data'
SIZES = ('0.8B', '2B', '4B')
FIELDS = ('id', 'video', 'task', 'gt', 'nC', 'minutes', 'size', 'pred_full',
          'pred_b1', 'right_full', 'right_b1', 'source')


def jsonl(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def metadata():
    questions = {}
    for q in jsonl(DATA / 'lvb_full_stream.jsonl'):
        nC = max(1, math.floor(float(q['realtime']) + 0.5 + 1e-6))
        questions[int(q['id'])] = dict(
            id=int(q['id']), video=q['video_rel'], task=q['task'], gt=q['gt'],
            nC=nC, minutes=nC / 60,
        )
    if len(questions) != 1549 or len({q['video'] for q in questions.values()}) != 103:
        raise ValueError('Expected 1,549 questions across 103 videos')
    return questions


def check_metadata(row, q, nC_key='nC'):
    for field in ('video', 'task', 'gt'):
        if str(row[field]) != str(q[field]):
            raise ValueError(f'Question {q["id"]} has mismatched {field}')
    if int(row[nC_key]) != q['nC']:
        raise ValueError(f'Question {q["id"]} has mismatched stream length')


def load_paired(size, directories, questions):
    rows = {}
    for directory, source in directories:
        for path in sorted(directory.glob('*.jsonl')):
            records = list(jsonl(path))
            if not records or records[-1]['kind'] != 'video':
                raise ValueError(f'{path}: missing video record')
            video = records[-1]
            if (video['smoke'] or video['info']['b1']['budget']['over_base_max'] != 0
                    or sum(video['info']['b1']['entries']) != 8192 * len(video['info']['b1']['entries'])):
                raise ValueError(f'{path}: smoke output or invalid B1 budget')
            for row in records[:-1]:
                i = int(row['id'])
                if i in rows:
                    raise ValueError(f'{size}: duplicate question {i}')
                q = questions[i]
                check_metadata(row, q)
                if row['kind'] != 'q' or q['video'] != path.stem or q['video'] != video['video']:
                    raise ValueError(f'{path}: unexpected record for question {i}')
                preds = {}
                for read in ('full', 'b1'):
                    scores = row['lg'][read]
                    if len(scores) != 4 or not all(map(math.isfinite, scores)):
                        raise ValueError(f'{path}: invalid {read} scores for question {i}')
                    preds[read] = int(np.argmax(scores))
                rows[i] = dict(q, size=size, pred_full=preds['full'], pred_b1=preds['b1'],
                               right_full=int(preds['full'] == q['gt']),
                               right_b1=int(preds['b1'] == q['gt']), source=source)
    if rows.keys() != questions.keys():
        missing = len(questions.keys() - rows.keys())
        raise ValueError(f'{size}: got {len(rows):,} of {len(questions):,} questions ({missing:,} missing)')
    return rows


def load_9b(questions):
    path = DATA / '9b'
    full = {}
    for subdir in ('lvb_main', 'lvb_topup'):
        for file in sorted((path / subdir).glob('*.jsonl')):
            for row in jsonl(file):
                if row['kind'] != 'q':
                    continue
                i = int(row['id'])
                check_metadata(row, questions[i], 'nvis')
                value = (row['pred'], row['correct'])
                if full.setdefault(i, value) != value:
                    raise ValueError(f'9B: conflicting full-KV duplicates for {i}')
    b1 = {}
    with (path / 'r70/an70_perq.csv').open(newline='') as source:
        for row in csv.DictReader(source):
            i = int(row['id'])
            check_metadata(row, questions[i])
            if i in b1:
                raise ValueError(f'9B: duplicate B1 question {i}')
            b1[i] = int(row['c_B1'])
    if len(full) != 1533 or b1.keys() != questions.keys():
        raise ValueError('Unexpected 9B coverage')
    rows = {}
    for i, (pred_full, right_full) in full.items():
        q = questions[i]
        # The archived B1 CSV only has correctness. A correct answer implies the label.
        pred_b1 = q['gt'] if b1[i] else ''
        rows[i] = dict(q, size='9B', pred_full=pred_full, pred_b1=pred_b1,
                       right_full=right_full, right_b1=b1[i], source='9b existing')
    return rows


def counts(rows):
    full = sum(r['right_full'] for r in rows)
    b1 = sum(r['right_b1'] for r in rows)
    return full, b1


def video_deltas(rows):
    per_video = defaultdict(list)
    minutes = {}
    for r in rows:
        per_video[r['video']].append(r['right_full'] - r['right_b1'])
        minutes[r['video']] = r['minutes']
    videos = sorted(per_video)
    sums = np.array([sum(per_video[v]) for v in videos])
    return sums, [np.mean(per_video[v]) for v in videos], [minutes[v] for v in videos]


def interval(sums):
    if not len(sums):
        return '—'
    rng = np.random.default_rng(115)
    idx = rng.integers(0, len(sums), size=(10_000, len(sums)))
    lo, hi = np.percentile(sums[idx].sum(axis=1), [2.5, 97.5])
    return f'{sums.sum():+d} [{lo:+.0f}, {hi:+.0f}]'


def summary_row(size, rows):
    full, b1 = counts(rows)
    sums, per_video, lengths = video_deltas(rows)
    rho, p = spearmanr(per_video, lengths)
    short = [r for r in rows if r['minutes'] <= 39]
    long = [r for r in rows if r['minutes'] > 39]
    note = 'Existing, cross-job/cross-script (ovo_stream4 full KV, m70 B1)' if size == '9B' else 'Paired within job'
    return (
        f'| {size} | {len(rows):,} | {full} ({full / len(rows):.1%}) | {b1} ({b1 / len(rows):.1%}) '
        f'| {interval(sums)} | {rho:+.2f} ({p:.3f}) '
        f'| {interval(video_deltas(short)[0])} ({len(short)} q) '
        f'| {interval(video_deltas(long)[0])} ({len(long)} q) | {note} |'
    )


def write_results(outdir, all_rows):
    with (outdir / 't001_perq.csv').open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for rows in all_rows.values():
            writer.writerows(rows[i] for i in sorted(rows))

    lines = ['# T001 — Full KV versus B1', '',
             'Differences are in correct answers, with 95% intervals from 10,000 video resamples. '
             'Spearman correlates the per-video accuracy difference with stream length.', '']
    table = [
        '| Size | Questions | Full KV | B1 | Full − B1 [95% CI] | Spearman ρ (p) | ≤39 min | >39 min | Source |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    shared = sorted(all_rows['9B'])
    lines += ['## Available questions by size', ''] + table
    lines += [summary_row(size, list(rows.values())) for size, rows in all_rows.items()]
    lines += ['', '## Same 1,533 questions for every size', ''] + table
    lines += [summary_row(size, [rows[i] for i in shared]) for size, rows in all_rows.items()]
    lines += ['', '## Results by question type', '',
              '| Size | Task | Questions | Full KV | B1 | Full − B1 [95% CI] |',
              '|---|---|---:|---:|---:|---:|']
    for size, rows in all_rows.items():
        for task in sorted({r['task'] for r in rows.values()}):
            selected = [r for r in rows.values() if r['task'] == task]
            full, b1 = counts(selected)
            lines.append(f'| {size} | {task} | {len(selected)} | {full} | {b1} '
                         f'| {interval(video_deltas(selected)[0])} |')
    lines += ['', '9B B1 predictions are blank for incorrect answers because the archived CSV records only correctness.']
    report = '\n'.join(lines) + '\n'
    (outdir / 'an115_out.md').write_text(report)
    print(report, end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outdir', type=Path)
    parser.add_argument('--reuse-08b', type=Path)
    parser.add_argument('--reuse-2b', type=Path)
    args = parser.parse_args()
    questions = metadata()
    all_rows = {}
    for size, reuse in zip(SIZES, (args.reuse_08b, args.reuse_2b, None)):
        dirs = [(args.outdir / f'Qwen3.5-{size}', 'new run')]
        if reuse:
            dirs.append((reuse, 'Spartan subset reused'))
        all_rows[size] = load_paired(size, dirs, questions)
    all_rows['9B'] = load_9b(questions)
    write_results(args.outdir, all_rows)


if __name__ == '__main__':
    main()
