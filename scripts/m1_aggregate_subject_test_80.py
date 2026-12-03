"""Aggregate three frozen M1 official-Test 80-draw runs without model selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def selected_row(summary, group):
    rows = [row for row in summary['rows']
            if row['group'] == group and row['draws'] == 80]
    if len(rows) != 1:
        raise ValueError('missing 80-draw row: ' + group)
    return rows[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--seed-runs', type=Path, nargs=3, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(args.protocol.read_text())
    protocol_sha = sha256(args.protocol)
    expected_seeds = set(map(int, protocol['weights']['diffusion']))
    subject = protocol['subject']
    if subject not in tuple(f'sub-{i:02d}' for i in range(1, 11)) or len(expected_seeds) != 3:
        raise ValueError('expected frozen subject three-seed protocol')
    summaries = []
    for run in args.seed_runs:
        summary = json.loads((run / 'summary.json').read_text())
        config = json.loads((run / 'config.json').read_text())
        seed = int(summary['model_seed'])
        if (summary['subject'] != subject or config['subject'] != subject
                or summary['protocol_sha256'] != protocol_sha
                or config['protocol_sha256'] != protocol_sha
                or summary['stimuli'] != 200 or summary['draws'] != 80
                or not summary['test_pt_accessed'] or summary['holdout_accessed']
                or config['sample_steps'] != protocol['sampler']['steps']
                or config['noise_seed'] != protocol['sampler']['noise_seed']
                or config['batch'] != protocol['sampler']['batch_stimuli']
                or config['diffusion_sha256'] != protocol['weights']['diffusion'][str(seed)]['sha256']):
            raise ValueError('seed run differs from frozen Test protocol: ' + str(run))
        summaries.append(summary)
    seeds = [int(summary['model_seed']) for summary in summaries]
    if set(seeds) != expected_seeds or len(set(seeds)) != 3:
        raise ValueError('missing or duplicate predetermined seeds')

    fields = ('mse', 'pearson', 'cosine')
    groups = ('diffusion_correct', 'diffusion_wrong', 'gaussian_residual')
    detail = []
    aggregate = {}
    for group in groups:
        records = []
        for summary in summaries:
            row = selected_row(summary, group)
            seed = int(summary['model_seed'])
            record = {'group': group, 'seed': seed,
                      **{field: float(row[field]) for field in fields},
                      'sl_local_20': float(summary['generated_vs_real_direct_sl_20_stimuli'][group]),
                      'specific_pearson': float(row['specific_pearson']),
                      'specific_top1': float(row['specific_top1'])}
            records.append(record)
            detail.append(record)
        aggregate[group] = {'mean': {}, 'sd': {}}
        for field in (*fields, 'sl_local_20', 'specific_pearson', 'specific_top1'):
            values = np.asarray([record[field] for record in records], dtype=np.float64)
            aggregate[group]['mean'][field] = float(values.mean())
            aggregate[group]['sd'][field] = float(values.std(ddof=1))

    args.output.mkdir(parents=True)
    with (args.output / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(sorted(detail, key=lambda row: (row['group'], row['seed'])))
    result = {'status': 'complete_exploratory_subject_official_test_80_draw',
              'subject': subject, 'model_seeds': sorted(seeds),
              'stimuli': 200, 'real_repeats': 80, 'generated_draws': 80,
              'protocol_sha256': protocol_sha, 'aggregate': aggregate,
              'wrong_minus_correct_MSE_by_seed': {
                  str(summary['model_seed']): summary['wrong_minus_correct_MSE']
                  for summary in summaries},
              'test_previously_viewed': True,
              'upstream_train_only_whitening': False,
              'SL_Xu_exact': False}
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'config.json').write_text(json.dumps({
        'protocol': str(args.protocol.resolve()),
        'seed_runs': [str(path.resolve()) for path in args.seed_runs],
        'seed_sd_ddof': 1,
        'model_selection_on_test': False}, indent=2) + '\n')
    print(json.dumps({'status': result['status'],
                      'main': aggregate['diffusion_correct']}), flush=True)


if __name__ == '__main__':
    main()
