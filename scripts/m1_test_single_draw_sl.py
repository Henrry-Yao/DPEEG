"""Backfill local SL for the exact fixed first draw of three official-test runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.m1_metrics import score_rows, score_synchronization_likelihood
from eeg_pipeline.m1_vae_interface import load_m1_vae
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from models.m1_residual_diffusion import ConditionalResidualDenoiser, DiffusionSchedule, ddim_sample
from scripts.m1_val_80_evaluate import checksum, extract_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed-runs', type=Path, nargs=3, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    (out / 'logs').mkdir(parents=True)
    (out / 'figures').mkdir()
    configs = [json.loads((p / 'config.json').read_text()) for p in args.seed_runs]
    if len({(c['mapper_checkpoint'], c['vae_checkpoint'], c['vit_checkpoint'],
             c['sample_steps'], c['noise_seed'], c['batch']) for c in configs}) != 1:
        raise ValueError('seed evaluation protocols differ')
    config = configs[0]
    if config['batch'] != 8 or config['sample_steps'] != 20 or config['noise_seed'] != 20261129:
        raise ValueError('first draw reconstruction settings differ')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_file = ROOT.parent / 'data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/test.pt'
    test = torch.load(test_file, map_location='cpu', weights_only=False)
    eeg = np.asarray(test['eeg'])
    images = np.asarray(test['img'])
    if eeg.shape != (200, 80, 63, 250) or images.shape != (200, 80) or any(
            len(set(row)) != 1 for row in images):
        raise ValueError('test shape/pairing differ')
    paths = [str(row[0]) for row in images]
    truth = torch.as_tensor(eeg, dtype=torch.float32).mean(1)
    tokens = extract_tokens(paths, config['vit_checkpoint'],
        ROOT.parent / 'data/things-eeg/Image_set_Resize', device, 8)
    map_ck = torch.load(config['mapper_checkpoint'], map_location='cpu', weights_only=False)
    if map_ck['vae_sha256'] != checksum(config['vae_checkpoint']) or map_ck['vit_sha256'] != checksum(
            config['vit_checkpoint']):
        raise ValueError('mapper weight provenance differs')
    mapper = ImageToEEGMeanLatent(**map_ck['model_config']).to(device).eval()
    mapper.load_state_dict(map_ck['state_dict'])
    vae, _ = load_m1_vae(config['vae_checkpoint'], list(test['ch_names']), device)
    mu = []
    with torch.no_grad():
        for part in tokens.split(8):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                mu.append(mapper(part.to(device).float()).float())
    mu = torch.cat(mu)
    sl_subset = np.linspace(0, 199, 20).round().astype(int)
    results = {}
    for run, run_config in zip(args.seed_runs, configs):
        previous = json.loads((run / 'summary.json').read_text())
        ck = torch.load(run_config['diffusion_checkpoint'], map_location='cpu', weights_only=False)
        if ck['seed'] != previous['model_seed'] or ck['vae_sha256'] != checksum(
                config['vae_checkpoint']) or ck['mapper_sha256'] != checksum(config['mapper_checkpoint']):
            raise ValueError('diffusion checkpoint provenance differs')
        model = ConditionalResidualDenoiser(**ck['model_config']).to(device).eval()
        model.load_state_dict(ck['state_dict'])
        schedule = DiffusionSchedule(**ck['schedule_config']).to(device)
        std, mean = ck['residual_std'].to(device).float(), ck['residual_mean'].to(device).float()
        pieces = []
        with torch.no_grad():
            for batch_no, start in enumerate(range(0, 200, 8)):
                stop = min(start + 8, 200)
                generator = torch.Generator(device=device).manual_seed(20261129 + 100003 * batch_no)
                residual = ddim_sample(model, schedule, tokens[start:stop].to(device).float(),
                                       mu[start:stop], 20, generator, clip_x0=3.)
                pieces.append(vae.decode(mu[start:stop] + residual * std + mean)[:, 0].float().cpu())
        pred = torch.cat(pieces)
        rows, _ = score_rows(pred, truth, prediction_ids=list(range(200)),
                             truth_ids=list(range(200)), unit='whitened_unitless')
        mse = float(rows['mse'].double().mean())
        first = next(row for row in previous['rows'] if row['group'] == 'diffusion_correct' and row['draws'] == 1)
        if abs(mse - first['mse']) > 1e-5:
            raise ValueError('first draw does not match saved 80-draw evaluation')
        results[str(ck['seed'])] = {'mse_verified': mse, 'sl_local_20': float(
            score_synchronization_likelihood(pred[sl_subset], truth[sl_subset]).mean())}
        del model, schedule
    (out / 'results.csv').write_text('seed,mse_verified,sl_local_20\n' + ''.join(
        f'{seed},{row["mse_verified"]},{row["sl_local_20"]}\n' for seed, row in results.items()))
    (out / 'summary.json').write_text(json.dumps({'status': 'first_draw_SL_backfill_verified',
        'results': results, 'test_previously_viewed': True}, indent=2) + '\n')
    (out / 'config.json').write_text(json.dumps({'seed_runs': [str(p) for p in args.seed_runs],
        'SL': 'local sparse direct SL, 20 fixed evenly spaced stimuli',
        'first_draw_reproduction': 'same per-batch first-draw noise seed and DDIM settings'}, indent=2) + '\n')
    (out / 'run_info.json').write_text(json.dumps({'command': ' '.join(sys.argv),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'torch': torch.__version__}, indent=2) + '\n')
    (out / 'logs/run.jsonl').write_text(json.dumps(results) + '\n')
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
