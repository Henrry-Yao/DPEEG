"""Read completed frozen M1 Test summaries without opening EEG or checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('mse', 'pearson', 'cosine', 'sl_local_20')


def subject_result(subject):
    if subject == 'sub-08':
        path = ROOT / 'expresult/M1.6/run_20261129_official_test_80_aggregate_complete/summary.json'
        key = 'DPEEG_80_mean'
    elif subject == 'sub-09':
        path = ROOT / 'expresult/M1.8/sub-09/test80_aggregate/summary.json'
        key = 'diffusion_correct'
    else:
        path = ROOT / 'expresult/M1_subjects' / subject / 'test80_aggregate/summary.json'
        key = 'diffusion_correct'
    if not path.is_file():
        return None
    summary = json.loads(path.read_text())
    if summary['stimuli'] != 200 or summary['generated_draws'] != 80 or len(summary['model_seeds']) != 3:
        raise ValueError('incomplete subject result: ' + str(path))
    group = summary['aggregate'][key]
    return {'subject': subject, 'source': str(path),
            'mean': {metric: group['mean'][metric] for metric in METRICS},
            'seed_sd': {metric: group['sd'][metric] for metric in METRICS}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    completed = []
    pending = []
    for index in range(1, 11):
        subject = f'sub-{index:02d}'
        record = subject_result(subject)
        (pending if record is None else completed).append(subject if record is None else record)
    cohort = None
    if completed:
        cohort = {'n_subjects': len(completed), 'descriptive_mean': {}, 'subject_sd': {}}
        for metric in METRICS:
            values = np.asarray([record['mean'][metric] for record in completed], dtype=np.float64)
            cohort['descriptive_mean'][metric] = float(values.mean())
            cohort['subject_sd'][metric] = float(values.std(ddof=1)) if len(values) > 1 else None
    result = {'status': 'complete_ten_subjects' if not pending else 'partial_subject_coverage',
              'completed': completed, 'pending': pending, 'cohort': cohort,
              'interpretation': 'descriptive only; subjects use historical whitening and Test is exploratory; local SL is not Xu-exact'}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
