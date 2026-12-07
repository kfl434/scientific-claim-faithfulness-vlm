"""Verify the saved Track 1 tables offline; no API calls or third-party packages."""
import argparse
import csv
import hashlib
import gzip
import json
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['Supported', 'Unsupported Causal Mechanistic', 'Unsupported Entity',
          'Scope Overgeneralization', 'Contradiction']

def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, mode='rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--gold', type=Path, help='300-record sample JSON from the private handoff.')
    sources.add_argument('--dataset', type=Path, help='Original traindev-track-1.jsonl from the task organizers.')
    args = parser.parse_args()
    if args.gold:
        gold = {int(r['record_index_0_based']): r for r in json.loads(args.gold.read_text(encoding='utf-8'))}
    else:
        data = args.dataset.read_bytes()
        manifest = json.loads((ROOT / 'data/sample_manifest.json').read_text(encoding='utf-8'))
        if hashlib.sha256(data).hexdigest() != manifest['dataset_sha256']:
            raise ValueError('Dataset SHA-256 differs from the recorded experiment source')
        records = [json.loads(line) for line in data.splitlines()]
        ids = manifest['natural_indices'] + manifest['enriched_indices']
        gold = {i: records[i] for i in ids}
    preds = read_csv(ROOT / 'results/predictions_4800.csv.gz')
    summary = read_csv(ROOT / 'results/summary.csv')
    class_rows = read_csv(ROOT / 'results/class_metrics.csv')
    if (len(gold), len(preds), len(summary), len(class_rows)) != (300, 4800, 64, 320):
        raise ValueError('Unexpected number of gold records, predictions, summary rows or class rows')
    by_condition = defaultdict(list)
    status = defaultdict(list)
    unique = set()
    for row in preds:
        idx = int(row['record_index_0_based'])
        key = row['group'], row['model'], row['method'], idx
        if key in unique or idx not in gold:
            raise ValueError(f'Duplicate or missing record: {key}')
        unique.add(key)
        by_condition[key[:3]].append(row)
        status[(row['group'], idx)].append(row['prediction_source'])
    common = {key for key, sources in status.items() if len(sources) == 16 and all(s == 'original' for s in sources)}
    classes = {(r['group'], r['sample_variant'], r['model'], r['method'], r['label']): r for r in class_rows}
    if len(classes) != 320:
        raise ValueError('Duplicate class metric keys')
    for row in summary:
        group, variant, model, method = (row[x] for x in ('group','sample_variant','model','method'))
        records = by_condition[(group, model, method)]
        if variant == 'original_only':
            records = [r for r in records if (group, int(r['record_index_0_based'])) in common]
        elif variant != 'with_recovery':
            raise ValueError(f'Unknown sample variant: {variant}')
        if len(records) != int(row['record_count']):
            raise ValueError('Unexpected group size')
        truth, guesses, paragraphs = [], [], []
        for r in records:
            options = [s['types'] for s in gold[int(r['record_index_0_based'])]['sentence_label']]
            predicted = json.loads(r['predicted_labels_json'])
            if len(options) != len(predicted) or not options:
                raise ValueError('Sentence count mismatch or empty record')
            correctness = []
            for labels, prediction in zip(options, predicted):
                if not labels or prediction not in LABELS or any(x not in LABELS for x in labels):
                    raise ValueError('Invalid label')
                ok = prediction in labels
                # Matches the official scorer: choose the predicted acceptable label,
                # otherwise the first acceptable gold label.
                truth.append(prediction if ok else labels[0])
                guesses.append(prediction)
                correctness.append(ok)
            paragraphs.append(all(correctness))
        metrics = []
        for label in LABELS:
            tp = sum(t == label and p == label for t,p in zip(truth,guesses))
            fp = sum(t != label and p == label for t,p in zip(truth,guesses))
            fn = sum(t == label and p != label for t,p in zip(truth,guesses))
            precision = tp / (tp+fp) if tp+fp else 0.0
            recall = tp / (tp+fn) if tp+fn else 0.0
            f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
            result = {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'f1':f1,
                      'support':truth.count(label),'predicted':guesses.count(label)}
            expected = classes[(group,variant,model,method,label)]
            for field,value in result.items():
                if abs(float(expected[field])-value) > 1e-10:
                    raise ValueError(f'Class mismatch: {(group,variant,model,method,label,field)}')
            metrics.append(f1)
        actual = {'sentence_macro_f1':sum(metrics)/5, 'paragraph_exact_match':sum(paragraphs)/len(paragraphs),
                  'sentence_accuracy':sum(t==p for t,p in zip(truth,guesses))/len(truth)}
        for field,value in actual.items():
            if abs(float(row[field])-value) > 1e-10:
                raise ValueError(f'Summary mismatch: {(group,variant,model,method,field)}')
    print('Verified: 4800 predictions, 64 summary rows, 320 class rows; both sample variants. No API calls.')

if __name__ == '__main__':
    main()
