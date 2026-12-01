"""Exploratory official-test CLIP RN50 -> EEG Ridge baseline, E04 Train fit only."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA
from eeg_pipeline.m1_metrics import score_rows, image_specific_scores, fixed_image_mismatch, score_synchronization_likelihood
from expresult.E12.extract_features import ImagePairs


def scored(pred, truth, ids, train_mean):
    rows, flags = score_rows(pred, truth, prediction_ids=ids, truth_ids=ids,
                             unit='whitened_unitless', train_mean=train_mean)
    return {**{k: float(v.double().mean()) for k, v in rows.items()},
            **image_specific_scores(pred, truth, ids), 'anomalies': flags}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / 'logs').mkdir(parents=True)
    (out / 'figures').mkdir()
    started = time.perf_counter()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_file = ROOT.parent / 'data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt'
    train = DPEEGProcessedDataset(train_file, ROOT / 'expresult/E04/split_manifest.csv', 'Train')
    test = torch.load(train_file.with_name('test.pt'), map_location='cpu', weights_only=False)
    eeg = np.asarray(test['eeg'])
    paths = np.asarray(test['img'])
    if eeg.shape != (200, 80, 63, 250) or paths.shape != (200, 80):
        raise ValueError('official test dimensions differ')
    if list(test['ch_names']) != train.channel_names or not np.allclose(test['times'][-250:], train.times):
        raise ValueError('test channel or time metadata differ')
    if any(len(set(row)) != 1 for row in paths):
        raise ValueError('test repeat images disagree')
    path_list = [str(row[0]) for row in paths]
    if len(set(path_list)) != 200:
        raise ValueError('duplicate test paths')
    truth = torch.as_tensor(eeg, dtype=torch.float32).mean(1)
    cache_path = ROOT / 'expresult/E12/features_RN50_original.pt'
    record = torch.load(cache_path, map_location='cpu', weights_only=False)
    train_paths = [str(train.images[i, 0]) for i in train.image_indices]
    val_ids = DPEEGProcessedDataset(train_file, ROOT / 'expresult/E04/split_manifest.csv',
                                    'Val', loaded_data=train.loaded_data).image_indices
    cache_paths = train_paths + [str(train.images[i, 0]) for i in val_ids]
    if record['train_count'] != len(train_paths) or record['paths_sha256'] != hashlib.sha256(
            '\n'.join(cache_paths).encode()).hexdigest():
        raise ValueError('E12 cached RN50 train features do not match E04')
    xtrain = record['features'][:len(train_paths)].float()
    if xtrain.shape != (11578, 1024):
        raise ValueError('unexpected RN50 train features')
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms('RN50', pretrained='openai')
    model = model.to(device).eval()
    loader = DataLoader(ImagePairs(path_list), batch_size=args.batch, shuffle=False,
                        num_workers=2, pin_memory=device.type == 'cuda')
    features = []
    with torch.no_grad():
        for original, _ in loader:
            z = model.encode_image(original.to(device)).float()
            features.append(torch.nn.functional.normalize(z, dim=-1).cpu())
    del model
    xtest = torch.cat(features)
    if xtest.shape != (200, 1024) or not torch.isfinite(xtest).all():
        raise ValueError('invalid test RN50 features')
    mean_sum = torch.zeros(63, 250, dtype=torch.float64)
    ytrain = []
    for offset in range(0, len(train.image_indices), 64):
        ids = train.image_indices[offset:offset + 64]
        block = torch.as_tensor(train.eeg[ids], dtype=torch.float32).mean(1)
        ytrain.append(block.reshape(len(ids), -1))
        mean_sum += block.double().sum(0)
    ytrain = torch.cat(ytrain)
    train_mean = (mean_sum / len(train.image_indices)).float()
    # Fixed alpha=10 from the E12/M1.3 Ridge protocol; no test-set model selection.
    xtrain = xtrain.to(device)
    xtest = xtest.to(device)
    ytrain = ytrain.to(device)
    xm, ym = xtrain.mean(0, keepdim=True), ytrain.mean(0, keepdim=True)
    xc = xtrain - xm
    gram = xc.T @ xc + 10. * torch.eye(1024, device=device)
    beta = torch.linalg.solve(gram, xc.T @ (ytrain - ym))
    predicted = ((xtest - xm) @ beta + ym).reshape(200, 63, 250).float().cpu()
    if not torch.isfinite(predicted).all():
        raise FloatingPointError('nonfinite Ridge prediction')
    del xtrain, xtest, ytrain, beta, gram
    ids = list(range(200))
    order = fixed_image_mismatch(ids, 20261129)
    groups = {'Train_mean': train_mean[None].expand(200, -1, -1),
              'RN50_Ridge_correct': predicted,
              'RN50_Ridge_wrong': predicted[order]}
    subset = np.linspace(0, 199, 20).round().astype(int)
    scores = {name: {**scored(p, truth, ids, train_mean),
                     'direct_sl_20': float(score_synchronization_likelihood(
                         p[subset], truth[subset]).mean())}
              for name, p in groups.items()}
    with (out / 'results.csv').open('w', newline='') as handle:
        fields = ['group', 'mse', 'pearson', 'cosine', 'r2', 'r2_vs_train_mean',
                  'amplitude_ratio', 'psd_log10_mae_2_30', 'spatial_cov_cosine',
                  'specific_pearson', 'specific_top1', 'candidate_images', 'direct_sl_20']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, result in scores.items():
            writer.writerow({k: result.get(k) if k != 'group' else name for k in fields})
    summary = {'status': 'exploratory_previously_viewed_official_test_RN50_Ridge',
               'scores': scores, 'n_test_images': 200, 'n_real_repeats': 80,
               'ridge_alpha': 10., 'ridge_fit': 'E04 Train-only 11578 stimuli x 4 EEG trials',
               'test_previously_viewed': True, 'upstream_train_only_whitening': False,
               'seconds': time.perf_counter() - started}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'config.json').write_text(json.dumps({'feature': 'OpenAI CLIP RN50 original image',
        'feature_cache': str(cache_path), 'ridge_alpha': 10., 'split_sha256': EXPECTED_SPLIT_SHA,
        'representation': 'legacy_whitened_exploratory', 'mismatch_seed': 20261129,
        'SL': 'local sparse direct SL; fixed 20 evenly spaced images; not Xu-identical'}, indent=2) + '\n')
    (out / 'run_info.json').write_text(json.dumps({'command': ' '.join(sys.argv),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'torch': torch.__version__, 'device': str(device)}, indent=2) + '\n')
    (out / 'logs/run.jsonl').write_text(json.dumps({'scores': scores}) + '\n')
    print(json.dumps({'status': summary['status'], 'scores': {k: v['mse'] for k, v in scores.items()},
                      'seconds': summary['seconds']}), flush=True)


if __name__ == '__main__':
    main()
