"""Offline paper analysis. Read only saved outputs and the verified official JSONL."""
import argparse
import csv
import gzip
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from classifier import core
from figures import render

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/'results'
DATA = ROOT/'data'
GROUPS = ('natural', 'enriched')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def counts(row, predictions):
    """Additive TP, predicted and adjusted reference counts per record."""
    out = np.zeros((3, 5), dtype=np.int32)
    for sentence, label in zip(row['sentence_label'], predictions, strict=True):
        gold = sentence['types']
        y = core.LABELS.index(label)
        ref = y if label in gold else core.LABELS.index(gold[0])
        out[0, y] += int(y == ref)
        out[1, y] += 1
        out[2, ref] += 1
    return out


def f1(t):
    denom = t[..., 1, :] + t[..., 2, :]
    return (2 * t[..., 0, :] / np.maximum(denom, 1)).mean(axis=-1)


def bootstrap(rows, manifest, pred, out):
    rng = np.random.default_rng(20261110)
    intervals, means = [], []
    for group in GROUPS:
        ids = manifest[group+'_indices']
        draws = rng.integers(0, len(ids), (2000, len(ids)))
        scores = defaultdict(list)
        for model in sorted({m for m, p in pred}):
            for prompt in 'ABCD':
                x = np.stack([counts(rows[i], pred[model, prompt][i]) for i in ids])
                value = float(f1(x.sum(axis=0)))
                scores[prompt].append(value)
                samples = f1(x[draws].sum(axis=1))
                if prompt == 'A':
                    base, baseline = value, samples
                    continue
                lo, hi = np.quantile(samples - baseline, [.025, .975])
                intervals.append(dict(group=group, model=model, prompt=prompt,
                                      delta_vs_A=value-base, low=lo, high=hi, draws=2000))
        for p, values in scores.items():
            means.append(dict(group=group, prompt=p, macro_f1=statistics.mean(values)))
    write(out/'bootstrap.csv', intervals)
    write(out/'prompt_means.csv', means)


def audit(rows, manifest, pred, out):
    entries = read(DATA/'review.csv')
    labels = {(int(x['record']), int(x['sentence'])-1): x['label'] for x in entries}
    records = {i for i, j in labels}
    assert len(records) == 40 and len(labels) == len(entries) == 225
    assert set(labels) == {(i,j) for i in records for j in range(len(rows[i]['sentence_label']))}
    review = {k:y for k,y in labels.items() if y}
    assert len(review) == 56
    assert sum(y not in rows[i]['sentence_label'][j]['types'] for (i,j),y in review.items()) == 7
    result = []
    for old in read(RES/'human_audit_summary.csv'):
        model, method = old['model'], old['prompt']
        def hits(keys):
            return sum(pred[model,method[0]][i][j] == review[i,j] for i,j in keys)
        n = hits(review)
        r = dict(model=model, prompt=method, reviewable_sentences=len(review),
                 matches=n, match_fraction=n/len(review))
        for g in GROUPS:
            keys = [k for k in review if k[0] in manifest[g+'_indices']]
            r[g+'_matches'], r[g+'_reviewable'] = hits(keys), len(keys)
        for tag, label in zip(['supported','contradiction','causal'],
                              ['Supported','Contradiction','Unsupported Causal Mechanistic']):
            keys = [k for k in review if review[k] == label]
            r[tag+'_matches'], r[tag+'_n'] = hits(keys), len(keys)
        assert all(str(r[k]) == val for k,val in old.items()), (r,old)
        result.append(r)
    assert len(result) == len(pred) == 16
    write(out/'human_audit_summary.csv', result)
    return result


def operations(pred, out):
    prices = {'DeepSeek-V4.1-Flash': (2,8), 'Qwen3.8-27B': (3,12),
              'Qwen3.6-35B-A3B': (1.8,10.8), 'Kimi-K2.6': (6.5,27)}
    cost = Counter()
    selected = defaultdict(list)
    truncated = Counter()
    for x in read(DATA/'usage.csv'):
        phase, model, p = x['phase'], x['model'], x['prompt']
        a,b = prices[model]
        cost[phase] += (a*int(x['input']) + b*int(x['output']))/1e6
        if phase == 'P':
            continue
        truncated[p] += int(x['truncated'])
        if int(x['keep']):
            selected[model,p,int(x['record'])].append(x)
    expected = {(m.split('/')[-1],p,i):len(y) for (m,p),by_id in pred.items()
                for i,y in by_id.items()}
    assert selected.keys() == expected.keys()
    for key, calls in selected.items():
        positions = sorted(int(x['sentence']) for x in calls)
        assert positions == [-1] or positions == list(range(expected[key])), key
    stats = []
    for p in 'ABCD':
        cells = [v for k,v in selected.items() if k[1] == p]
        def avg(field):
            return statistics.mean(sum(int(x[field]) for x in c) for c in cells)
        ok = sum(all(int(x['compliant']) for x in c) for c in cells)
        stats.append(dict(prompt=p,cells=len(cells),output_tokens=avg('output'),
                          seconds=avg('ms')/1000,compliance=ok/len(cells),
                          truncated_attempts=truncated[p]))
    write(out/'operations.csv', stats)
    caps = Counter(c[0]['cap'] for c in selected.values())
    assert all(len({x['cap'] for x in c}) == 1 for c in selected.values())
    print('Estimated CNY by phase', dict(cost), 'Total', round(sum(cost.values()), 7))
    (out/'cost.json').write_text(json.dumps(dict(cny=cost,total=sum(cost.values()),
                                                 cell_caps=caps),indent=2),encoding='utf8')


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable all checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('local/traindev-track-1.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('build'))
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(RES) or out.is_relative_to(DATA):
        raise ValueError('Choose a separate output directory.')
    out.mkdir(parents=True, exist_ok=True)
    rows, manifest = core.load_data(args.dataset, DATA/'sample_manifest.json')
    split = core.make_split(rows, manifest)
    assert split == json.loads((RES/'classifier/classifier_split.json').read_text('utf8'))
    for script, extra in [('verify_results', []), ('analyze_error_taxonomy',['--output-dir',out])]:
        subprocess.run([sys.executable, ROOT/'scripts'/f'{script}.py','--dataset',args.dataset,
                        *extra], check=True, stdout=subprocess.DEVNULL)
    for path in (RES/'error_analysis').glob('*.csv'):
        assert read(path) == read(out/path.name), path
    pred = defaultdict(dict)
    with gzip.open(RES/'predictions_4800.csv.gz','rt',encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):
            pred[x['model'],x['method'][0]][int(x['record_index_0_based'])] = json.loads(x['predicted_labels_json'])
    official = {}
    scorer = args.dataset.parent/'official_evaluate.py'
    if scorer.exists():
        from prepare_evaluation_data import verify, SCORER
        official['__name__'] = 'track1'
        exec(compile(verify(scorer, SCORER), SCORER, 'exec'), official)
    main_table = []
    for x in read(RES/'classifier/comparison.csv'):
        g,m,p = x['group'],x['model'],x['method']
        ids = manifest[g+'_indices']
        if m.startswith('CLIP'):
            source = RES/f"classifier/prediction_seed_{m.split()[-1]}_{g}.json"
            by_id = {int(k):v for k,v in json.loads(source.read_text('utf8'))['predictions'].items()}
        else:
            by_id = pred[m,p[0]]
        scores = core.score([rows[i] for i in ids],[by_id[i] for i in ids])
        if official:
            upstream = official['evaluate_track1']([rows[i] for i in ids],
                        [{'labels':by_id[i]} for i in ids], match='line')
            for k in ['macro_f1','pem']:
                assert abs(upstream[k]-scores[k]) < 1e-10
        for k in ['macro_f1','pem']:
            assert abs(scores[k]-float(x[k])) < 1e-10
        main_table.append(dict(group=g,model=m,method=p,macro_f1=scores['macro_f1'],pem=scores['pem']))
    if official:
        print('Verified 36 rows against the pinned official scorer.')
    assert len(main_table) == 36
    write(out/'main_table.csv', main_table)
    bootstrap(rows, manifest, pred, out)
    audit_rows = audit(rows, manifest, pred, out)
    operations(pred, out)
    render(out, main_table, read(out/'per_class_official_metrics.csv'), audit_rows)
    print('PASS: saved predictions, splits, error tables, audit and comparison. Output:',out)


if __name__ == '__main__':
    main()
