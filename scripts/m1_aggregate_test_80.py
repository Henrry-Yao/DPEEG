"""Summarize three frozen diffusion seeds and the official-test Ridge baseline."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed-runs', type=Path, nargs=3, required=True)
    parser.add_argument('--ridge-run', type=Path, required=True)
    parser.add_argument('--mapper-run', type=Path, required=True)
    parser.add_argument('--single-draw-sl-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / 'logs').mkdir(parents=True)
    (out / 'figures').mkdir()
    summaries = [json.loads((path / 'summary.json').read_text()) for path in args.seed_runs]
    configs = [json.loads((path / 'config.json').read_text()) for path in args.seed_runs]
    seeds = [item['model_seed'] for item in summaries]
    if len(set(seeds)) != 3 or any(item['stimuli'] != 200 or item['draws'] != 80 or
                                  item['test_pt_accessed'] is not True for item in summaries):
        raise ValueError('incomplete or duplicate official-test seed runs')
    for key in ('mapper_checkpoint', 'vae_checkpoint', 'vit_checkpoint', 'sample_steps',
                'noise_seed', 'clip_x0', 'split_sha256'):
        if len({str(config[key]) for config in configs}) != 1:
            raise ValueError('seed protocol mismatch: ' + key)
    metric_names = ('mse', 'pearson', 'cosine', 'r2', 'amplitude_ratio',
                    'psd_log10_mae_2_30', 'spatial_cov_cosine', 'specific_pearson',
                    'specific_top1')
    rows = [csv_rows(path / 'results.csv') for path in args.seed_runs]
    single_sl_rows = csv_rows(args.single_draw_sl_run / 'results.csv')
    single_sl = {int(row['seed']): row for row in single_sl_rows}
    if set(single_sl) != set(seeds):
        raise ValueError('first-draw SL seed coverage differs')
    selections = {
        'DPEEG_1_draw': ('diffusion_correct', 1),
        'DPEEG_80_mean': ('diffusion_correct', 80),
        'DPEEG_80_wrong': ('diffusion_wrong', 80),
        'DPEEG_Mapper': ('deterministic_mapper', 1),
        'Gaussian_80_mean': ('gaussian_residual', 80),
    }
    output_rows = []
    aggregates = {}
    for label, (group, draws) in selections.items():
        selected = []
        for seed, seed_rows, summary in zip(seeds, rows, summaries):
            matches = [row for row in seed_rows if row['group'] == group and int(row['draws']) == draws]
            if len(matches) != 1:
                raise ValueError('missing model row: ' + label)
            row = matches[0]
            sl = summary['generated_vs_real_direct_sl_20_stimuli'].get(group) if draws == 80 else None
            if label == 'DPEEG_1_draw':
                sl = float(single_sl[seed]['sl_local_20'])
                if abs(float(single_sl[seed]['mse_verified']) - float(row['mse'])) > 1e-5:
                    raise ValueError('first-draw SL/MSE verification differs')
            if group == 'deterministic_mapper':
                sl = summary['generated_vs_real_direct_sl_20_stimuli'][group]
            result = {'group': label, 'seed': seed, 'draws': draws, 'sl_local_20': sl,
                      **{metric: float(row[metric]) for metric in metric_names}}
            output_rows.append(result)
            selected.append(result)
        aggregates[label] = {'mean': {}, 'sd': {}}
        for metric in (*metric_names, 'sl_local_20'):
            values = [row[metric] for row in selected if row[metric] is not None]
            if values:
                aggregates[label]['mean'][metric] = float(np.mean(values))
                aggregates[label]['sd'][metric] = float(np.std(values, ddof=1))
    ridge_rows = csv_rows(args.ridge_run / 'results.csv')
    if len(ridge_rows) != 3:
        raise ValueError('incomplete Ridge comparison')
    for row in ridge_rows:
        output_rows.append({'group': row['group'], 'seed': 'fixed_baseline', 'draws': 1,
                            'sl_local_20': float(row['direct_sl_20']),
                            **{metric: float(row[metric]) for metric in metric_names}})
    mapper_rows = csv_rows(args.mapper_run / 'results.csv')
    if {row['group'] for row in mapper_rows} != {'DPEEG_Mapper', 'DPEEG_Mapper_wrong'}:
        raise ValueError('mapper correct/wrong comparison missing')
    mapper_correct = next(row for row in mapper_rows if row['group'] == 'DPEEG_Mapper')
    if abs(float(mapper_correct['mse']) - aggregates['DPEEG_Mapper']['mean']['mse']) > 1e-5:
        raise ValueError('mapper scores disagree across frozen inference runs')
    for row in mapper_rows:
        output_rows.append({'group': row['group'], 'seed': 'fixed_baseline', 'draws': 1,
                            'sl_local_20': float(row['sl_local_20']),
                            **{metric: float(row[metric]) for metric in metric_names}})
    fields = ['group', 'seed', 'draws', *metric_names, 'sl_local_20']
    with (out / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    curve = {}
    for k in (1, 2, 4, 8, 16, 32, 40, 80):
        measures = []
        for seed_rows in rows:
            match = [row for row in seed_rows if row['group'] == 'diffusion_correct' and int(row['draws']) == k]
            if len(match) != 1:
                raise ValueError('missing generation-count row')
            measures.append(match[0])
        curve[k] = {metric: {'mean': float(np.mean([float(row[metric]) for row in measures])),
                             'sd': float(np.std([float(row[metric]) for row in measures], ddof=1))}
                    for metric in ('mse', 'pearson', 'cosine')}
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ks = list(curve)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
        for axis, metric in zip(ax, ('mse', 'pearson', 'cosine')):
            means = [curve[k][metric]['mean'] for k in ks]
            sds = [curve[k][metric]['sd'] for k in ks]
            axis.errorbar(ks, means, yerr=sds, marker='o', capsize=2)
            axis.set(xlabel='Generated draws per image', ylabel=metric, xscale='log')
            axis.grid(alpha=.3)
        fig.suptitle('Previously viewed official test.pt: 200 stimuli, real 80-trial mean')
        fig.tight_layout()
        fig.savefig(out / 'figures/generation_count_curve.png', dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    advantages = [item['wrong_minus_correct_MSE'] for item in summaries]
    summary = {'status': 'complete_exploratory_official_test_unified_80_mean',
               'stimuli': 200, 'real_repeats': 80, 'generated_draws': 80,
               'model_seeds': seeds, 'aggregate': aggregates, 'generation_count_curve': curve,
               'wrong_minus_correct_MSE_by_seed': advantages,
               'wrong_minus_correct_MSE_mean': float(np.mean(advantages)),
               'wrong_minus_correct_MSE_sd': float(np.std(advantages, ddof=1)),
               'ridge_scores': {row['group']: row for row in ridge_rows},
               'mapper_correct_wrong_scores': {row['group']: row for row in mapper_rows},
               'sl_local': 'direct sparse synchronization likelihood on 20 fixed evenly spaced stimuli; not Xu-exact',
               'test_previously_viewed': True, 'upstream_train_only_whitening': False,
               'viBE_direct_numeric_comparison_valid': False}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'config.json').write_text(json.dumps({'seed_runs': [str(p.resolve()) for p in args.seed_runs],
        'ridge_run': str(args.ridge_run.resolve()),
        'mapper_run': str(args.mapper_run.resolve()),
        'single_draw_sl_run': str(args.single_draw_sl_run.resolve()),
        'metric': 'M1.1 per-image flatten then average 200 stimuli',
        'truth': 'mean of 80 real repeats; unit=whitened_unitless',
        'main_predictions': 'mean of 80 generated draws per image',
        'model_selection': 'none on official test; weights fixed from prior Val selection'}, indent=2) + '\n')
    (out / 'run_info.json').write_text(json.dumps({'command': ' '.join(sys.argv),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'numpy': np.__version__}, indent=2) + '\n')
    (out / 'logs/aggregate.jsonl').write_text(json.dumps({'seeds': seeds, 'rows': len(output_rows)}) + '\n')
    print(json.dumps({'status': summary['status'], 'wrong_minus_correct_MSE_mean':
                      summary['wrong_minus_correct_MSE_mean']}), flush=True)


if __name__ == '__main__':
    main()
