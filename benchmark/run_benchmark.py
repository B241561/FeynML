"""
Score the static rules against hand-labelled projects.

    python benchmark/run_benchmark.py            # all projects
    python benchmark/run_benchmark.py --json     # machine-readable

A finding matches a labelled bug when rule_id and file are equal and the line
is within LINE_TOLERANCE. Every unmatched finding is a false positive
(including all findings on clean/fixed projects). The rules are not tuned on
the holdout split: it was written after the rules were frozen.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from engine.codebase.pipeline import analyze_directory  # noqa: E402

LINE_TOLERANCE = 2


def score_project(name, expected):
    report = analyze_directory(os.path.join(HERE, name))
    found = [f for f in report['findings'] if f['source'] == 'rule']
    unmatched = list(expected)
    tp, fp = [], []
    for f in found:
        hit = next((e for e in unmatched if e['rule_id'] == f['rule_id'] and e['file'] == f['file']
                    and f['line'] is not None and abs(e['line'] - f['line']) <= LINE_TOLERANCE), None)
        if hit:
            unmatched.remove(hit)
            tp.append(f)
        else:
            fp.append(f)
    return {'project': name, 'tp': len(tp), 'fp': len(fp), 'fn': len(unmatched),
            'false_positives': [f"{f['rule_id']} {f['file']}:{f['line']}" for f in fp],
            'missed': [f"{e['rule_id']} {e['file']}:{e['line']}" for e in unmatched]}


def summarise(rows):
    tp = sum(r['tp'] for r in rows)
    fp = sum(r['fp'] for r in rows)
    fn = sum(r['fn'] for r in rows)
    return {'tp': tp, 'fp': fp, 'fn': fn,
            'precision': round(tp / (tp + fp), 3) if tp + fp else None,
            'recall': round(tp / (tp + fn), 3) if tp + fn else None}


def main():
    with open(os.path.join(HERE, 'ground_truth.json')) as handle:
        truth = json.load(handle)
    results = {}
    for split in ('dev', 'holdout'):
        rows = [score_project(name, spec['bugs']) for name, spec in truth['projects'].items()
                if spec['split'] == split]
        results[split] = {'projects': rows, 'total': summarise(rows)}
    if '--json' in sys.argv:
        print(json.dumps(results, indent=2))
        return
    for split, data in results.items():
        print(f'\n== {split} ==')
        for row in data['projects']:
            print(f"{row['project']:<28} TP {row['tp']}  FP {row['fp']}  FN {row['fn']}")
            for item in row['false_positives']:
                print(f'    false positive: {item}')
            for item in row['missed']:
                print(f'    missed:         {item}')
        t = data['total']
        print(f"TOTAL  TP {t['tp']}  FP {t['fp']}  FN {t['fn']}  precision {t['precision']}  recall {t['recall']}")


if __name__ == '__main__':
    main()
