"""Frozen ViT mapper correct/wrong official-test condition check."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_metrics import fixed_image_mismatch, score_rows, image_specific_scores, score_synchronization_likelihood
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from scripts.m1_val_80_evaluate import checksum, extract_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mapper-checkpoint', type=Path, required=True)
    parser.add_argument('--vae-checkpoint', type=Path, required=True)
    parser.add_argument('--vit-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / 'logs').mkdir(parents=True)
    (out / 'figures').mkdir()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.mapper_checkpoint, map_location='cpu', weights_only=False)
    if (checkpoint['vae_sha256'] != checksum(args.vae_checkpoint) or
            checkpoint['vit_sha256'] != checksum(args.vit_checkpoint) or
            checkpoint['split_sha256'] != EXPECTED_SPLIT_SHA or checkpoint['representation'] != LABEL):
        raise ValueError('frozen mapper provenance mismatch')
    train_file = ROOT.parent / 'data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt'
    train = DPEEGProcessedDataset(train_file, ROOT / 'expresult/E04/split_manifest.csv', 'Train')
    test = torch.load(train_file.with_name('test.pt'), map_location='cpu', weights_only=False)
    eeg, images = np.asarray(test['eeg']), np.asarray(test['img'])
    if eeg.shape != (200, 80, 63, 250) or images.shape != (200, 80):
        raise ValueError('unexpected official test shape')
    if list(test['ch_names']) != train.channel_names or not np.allclose(test['times'][-250:], train.times):
        raise ValueError('channel or time mismatch')
    if any(len(set(row)) != 1 for row in images):
        raise ValueError('test image mismatch across repeats')
    paths = [str(row[0]) for row in images]
    tokens = extract_tokens(paths, args.vit_checkpoint,
                            ROOT.parent / 'data/things-eeg/Image_set_Resize', device, 8)
    mapper = ImageToEEGMeanLatent(**checkpoint['model_config']).to(device).eval()
    mapper.load_state_dict(checkpoint['state_dict'])
    vae, _ = load_m1_vae(args.vae_checkpoint, train.channel_names, device)
    predicted = []
    with torch.no_grad():
        for batch in tokens.split(8):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                z = mapper(batch.to(device).float()).float()
            predicted.append(vae.decode(z)[:, 0].float().cpu())
    predicted = torch.cat(predicted)
    truth = torch.as_tensor(eeg, dtype=torch.float32).mean(1)
    order = fixed_image_mismatch(range(200), 20261129)
    subset = np.linspace(0, 199, 20).round().astype(int)
    groups = {'DPEEG_Mapper': predicted, 'DPEEG_Mapper_wrong': predicted[order]}
    scores = {}
    for name, wave in groups.items():
        rows, anomalies = score_rows(wave, truth, prediction_ids=list(range(200)),
                                     truth_ids=list(range(200)), unit='whitened_unitless')
        scores[name] = {**{k: float(v.double().mean()) for k, v in rows.items()},
                        **image_specific_scores(wave, truth, list(range(200))),
                        'sl_local_20': float(score_synchronization_likelihood(
                            wave[subset], truth[subset]).mean()), 'anomalies': anomalies}
    with (out / 'results.csv').open('w', newline='') as handle:
        fields = ['group', 'mse', 'pearson', 'cosine', 'r2', 'amplitude_ratio',
                  'psd_log10_mae_2_30', 'spatial_cov_cosine', 'specific_pearson',
                  'specific_top1', 'sl_local_20']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, item in scores.items():
            writer.writerow({k: name if k == 'group' else item.get(k) for k in fields})
    summary = {'status': 'exploratory_frozen_mapper_correct_wrong_official_test',
               'scores': scores, 'n_test_images': 200, 'real_repeats': 80,
               'test_previously_viewed': True, 'upstream_train_only_whitening': False}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'config.json').write_text(json.dumps({'mapper_checkpoint': str(args.mapper_checkpoint),
        'vae_checkpoint': str(args.vae_checkpoint), 'vit_checkpoint': str(args.vit_checkpoint),
        'mismatch_seed': 20261129, 'representation': LABEL,
        'SL': 'local sparse direct SL on fixed 20-image subset'}, indent=2) + '\n')
    (out / 'run_info.json').write_text(json.dumps({'command': ' '.join(sys.argv),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'torch': torch.__version__, 'device': str(device)}, indent=2) + '\n')
    (out / 'logs/run.jsonl').write_text(json.dumps(scores) + '\n')
    print(json.dumps({name: {'mse': item['mse'], 'pearson': item['pearson']}
                      for name, item in scores.items()}), flush=True)


if __name__ == '__main__':
    main()
