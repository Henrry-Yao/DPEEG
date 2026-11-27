"""Formal V4 image-to-EEG training, sampling and evaluation (E04 Train/Val only)."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from eeg_pipeline.dpeeg import DPEEGProcessedDataset
from eeg_pipeline.v4_metrics import waveform_rows, summarize, signal_stats
from models.v4_formal import LinearTemporalAE, ImageLatentDenoiser, cosine_alpha_bars, diffuse, sample_ddim


ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def path(value, subject='sub-08'):
    p = Path(str(value).format(subject=subject))
    return p if p.is_absolute() else (ROOT / p).resolve()


def config_and_dir(args):
    cfg = yaml.safe_load(path(args.config).read_text())
    if args.subject != cfg['subject']:
        raise ValueError('M1 is validated for sub-08 only; subject-specific data/features are required')
    out = path(cfg['output_dir']) / args.subject
    out.mkdir(parents=True, exist_ok=True)
    return cfg, out


def save_json(file, value):
    Path(file).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def load_data(cfg):
    pt = path(cfg['data_path'], cfg['subject'])
    data = torch.load(pt, map_location='cpu', weights_only=False)
    train = DPEEGProcessedDataset(pt, path(cfg['split_manifest']), 'Train', loaded_data=data)
    val = DPEEGProcessedDataset(pt, path(cfg['split_manifest']), 'Val', loaded_data=data)
    return train, val


def load_features(cfg, train, val):
    record = torch.load(path(cfg['vision_features']), map_location='cpu', weights_only=False)
    features = record['features'].float()
    if features.shape != (len(train.image_indices) + len(val.image_indices), 1024):
        raise ValueError('E12 RN50 feature shape mismatch')
    paths = [str(train.images[i, 0]) for i in train.image_indices + val.image_indices]
    digest = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
    if record['paths_sha256'] != digest or record['train_count'] != len(train.image_indices):
        raise ValueError('E12 RN50 feature pairing mismatch')
    return features[:len(train.image_indices)], features[len(train.image_indices):]


def train_ae(cfg, out, train, val, force=False):
    file = out / 'ae.pt'
    if file.exists() and not force:
        return file
    model = LinearTemporalAE().to(DEVICE)
    source = path(cfg['ae']['reuse_checkpoint'])
    if source.exists() and not force:
        ck = torch.load(source, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['state_dict'])
        model.eval()
        with torch.no_grad():
            ids = val.image_indices[:256]
            x = torch.as_tensor(np.asarray(val.eeg[ids, 0]), dtype=torch.float32, device=DEVICE)
            rmse = float((model(x)[0] - x).square().mean().sqrt())
        torch.save({'state_dict': model.cpu().state_dict(), 'source': str(source),
                    'val_rmse_256_first_trial': rmse, 'representation': cfg['representation']}, file)
        print('AE reused', file, 'val RMSE', rmse, flush=True)
        return file
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['ae']['learning_rate'])
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    history = []
    best = math.inf
    bad = 0
    rng = np.random.default_rng(20261124)
    for epoch in range(cfg['ae']['train_epochs']):
        model.train()
        ids = rng.permutation(len(train))
        losses = []
        for batch in np.array_split(ids, math.ceil(len(ids) / cfg['ae']['batch_size'])):
            stimulus = np.asarray(train.image_indices)[batch // 4]
            trial = batch % 4
            x = torch.as_tensor(np.asarray(train.eeg[stimulus, trial]), dtype=torch.float32, device=DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == 'cuda'):
                reconstruction, _ = model(x)
                loss = F.mse_loss(reconstruction, x)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in np.array_split(np.arange(len(val)), math.ceil(len(val) / 128)):
                x = torch.as_tensor(np.asarray(val.eeg[np.asarray(val.image_indices)[batch // 4], batch % 4]), dtype=torch.float32, device=DEVICE)
                val_losses.append(float(F.mse_loss(model(x)[0], x)))
        score = float(np.mean(val_losses))
        history.append({'epoch': epoch + 1, 'train_mse': float(np.mean(losses)), 'val_mse': score})
        print('AE', history[-1], flush=True)
        if score < best - 1e-5:
            best, bad = score, 0
            torch.save({'state_dict': model.state_dict(), 'val_mse': score, 'epoch': epoch + 1,
                        'representation': cfg['representation']}, file)
        else:
            bad += 1
            if bad >= cfg['ae']['patience']:
                break
    save_json(out / 'ae_history.json', history)
    return file


def load_ae(out):
    model = LinearTemporalAE().to(DEVICE)
    model.load_state_dict(torch.load(out / 'ae.pt', map_location='cpu', weights_only=False)['state_dict'])
    return model.eval()


@torch.no_grad()
def encode_split(ae, split):
    ids = np.asarray(split.image_indices)
    result = []
    for start in range(0, len(ids), 128):
        batch = np.asarray(split.eeg[ids[start:start + 128]], dtype=np.float32)
        x = torch.from_numpy(batch.reshape(-1, 63, 250)).to(DEVICE)
        result.append(ae.encoder(x).reshape(len(batch), 4, 64, 63).half().cpu())
    return torch.cat(result)


def fit_ridge(x, y, alpha):
    """Intercept is unregularized; solve 1024x1024 in float32."""
    x, y = x.float().to(DEVICE), y.float().to(DEVICE)
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    gram = xc.T @ xc
    gram.diagonal().add_(alpha)
    coef = torch.linalg.solve(gram, xc.T @ (y - ym))
    return {'coef': coef.cpu().half(), 'x_mean': xm.cpu(), 'y_mean': ym.cpu().half()}


def ridge_predict(fit, x):
    return ((x.float() - fit['x_mean'].to(x.device)) @ fit['coef'].float().to(x.device)
            + fit['y_mean'].float().to(x.device))


def prepare_conditioning(cfg, out, train, val, ftrain, fval, ae):
    file = out / 'conditioning.pt'
    ztrain = encode_split(ae, train)
    zval = encode_split(ae, val)
    if file.exists():
        record = torch.load(file, map_location='cpu', weights_only=False)
        return record, ztrain, zval
    alpha = cfg['diffusion']['ridge_alpha']
    latent_ridge = fit_ridge(ftrain, ztrain.float().mean(1).flatten(1), alpha)
    mean_train = ridge_predict(latent_ridge, ftrain).reshape(-1, 64, 63)
    # Train-only residual statistics; each stimulus contributes four trials.
    residual = ztrain.float() - mean_train[:, None]
    residual_mu = residual.mean((0, 1))
    residual_std = residual.std((0, 1)).clamp_min(.05)
    mean_latent_mu = mean_train.mean(0)
    mean_latent_std = mean_train.std(0).clamp_min(.05)
    # Fit direct EEG Ridge using stimulus means in chunks to limit peak RAM.
    yparts = []
    for start in range(0, len(train.image_indices), 128):
        ids = train.image_indices[start:start + 128]
        yparts.append(torch.from_numpy(np.asarray(train.eeg[ids], dtype=np.float32).mean(1).reshape(len(ids), -1)))
    ytrain = torch.cat(yparts)
    eeg_ridge = fit_ridge(ftrain, ytrain, alpha)
    eeg_mean = ytrain.mean(0).reshape(63, 250)
    del ytrain, yparts
    stats = []
    for start in range(0, len(train.image_indices), 128):
        ids = train.image_indices[start:start + 128]
        x = torch.from_numpy(np.asarray(train.eeg[ids], dtype=np.float32))
        stats.append(x)
        if sum(len(v) for v in stats) >= 1024:
            break
    ref = torch.cat(stats)
    train_ref = {'abs_q99': float(torch.quantile(ref.abs().flatten()[::16].contiguous(), .99)),
                 'variance': float(ref.var()), 'repeat_variance': float((ref - ref.mean(1, keepdim=True)).square().mean())}
    record = {'latent_ridge': latent_ridge, 'eeg_ridge': eeg_ridge, 'eeg_mean': eeg_mean,
              'residual_mu': residual_mu.half(), 'residual_std': residual_std.half(),
              'mean_latent_mu': mean_latent_mu.half(), 'mean_latent_std': mean_latent_std.half(),
              'train_reference': train_ref, 'representation': cfg['representation']}
    torch.save(record, file)
    save_json(out / 'train_reference.json', train_ref)
    return record, ztrain, zval


def latent_context(cond, features, device=DEVICE):
    mean = ridge_predict(cond['latent_ridge'], features).reshape(-1, 64, 63)
    normalized = ((mean - cond['mean_latent_mu'].float().to(mean.device)) /
                  cond['mean_latent_std'].float().to(mean.device))
    return mean.to(device), normalized.to(device)


@torch.no_grad()
def generate_batch(model, ae, cond, features, cfg, seed, *, use_condition=True, trace=False):
    """Only image-derived features, subject and random seed are needed."""
    features = features.float().to(DEVICE)
    mean, context = latent_context(cond, features)
    if not use_condition:
        mean = torch.zeros_like(mean) + ridge_predict(cond['latent_ridge'], torch.zeros_like(features).cpu()).reshape(-1, 64, 63).to(DEVICE)
        context = torch.zeros_like(context)
    bars = cosine_alpha_bars(cfg['diffusion']['steps'], DEVICE, cfg['diffusion']['terminal_alpha_min'])
    normalized, trace_rows = sample_ddim(model, features, context, bars,
                                         seed=seed, sample_steps=cfg['diffusion']['sample_steps'],
                                         clip_x0=cfg['diffusion']['clip_x0'],
                                         use_condition=use_condition, trace=trace)
    latent = normalized * cond['residual_std'].float().to(DEVICE) + cond['residual_mu'].float().to(DEVICE) + mean
    eeg = ae.decoder(latent)
    return eeg.float().cpu(), trace_rows


def validation_score(model, ae, cond, fval, zval, val, cfg, epoch, seed):
    model.eval()
    n = min(cfg['diffusion']['validation_stimuli'], len(fval))
    # Fixed, evenly spaced Val stimuli, chosen without looking at EEG outcomes.
    positions = torch.linspace(0, len(fval) - 1, n).round().long()
    all_draws = []
    with torch.no_grad():
        for draw in range(cfg['diffusion']['validation_draws']):
            chunks = []
            for chunk in positions.split(16):
                y, _ = generate_batch(model, ae, cond, fval[chunk], cfg, seed + draw)
                chunks.append(y)
            all_draws.append(torch.cat(chunks))
    predicted = torch.stack(all_draws).mean(0)
    truth = torch.from_numpy(np.asarray(val.eeg[np.asarray(val.image_indices)[positions.numpy()]], dtype=np.float32).mean(1))
    baseline = cond['eeg_mean'].expand_as(truth)
    scores = summarize(waveform_rows(predicted, truth, baseline))
    scores.update({'epoch': epoch, 'sample_std': float(torch.stack(all_draws).std()),
                   'repeat_variance': float(torch.stack(all_draws).var(0).mean())})
    return scores


def train_diffusion(cfg, out, train, val, ftrain, fval, ae, cond, ztrain, zval,
                    *, seeds=None, max_epochs=None):
    dcfg = cfg['diffusion']
    seeds = seeds or dcfg['seeds']
    target_epochs = max_epochs or dcfg['epochs']
    mean_train, context_train = latent_context(cond, ftrain, device='cpu')
    residual = ((ztrain.float() - mean_train[:, None] - cond['residual_mu'].float()) /
                cond['residual_std'].float()).half()
    del ztrain
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = ImageLatentDenoiser(width=dcfg['width']).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=dcfg['learning_rate'], weight_decay=dcfg['weight_decay'])
        scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
        bestfile = out / f'diffusion_seed{seed}_best.pt'
        lastfile = out / f'diffusion_seed{seed}_last.pt'
        historyfile = out / f'diffusion_seed{seed}_history.json'
        history = json.loads(historyfile.read_text()) if historyfile.exists() else []
        best = min((row['val_rmse'] for row in history if 'val_rmse' in row), default=math.inf)
        start = 0
        if lastfile.exists():
            last = torch.load(lastfile, map_location=DEVICE, weights_only=False)
            model.load_state_dict(last['state_dict'])
            optimizer.load_state_dict(last['optimizer'])
            scaler.load_state_dict(last['scaler'])
            start = last['epoch']
        bad = 0
        rng = np.random.default_rng(seed + start)
        bars = cosine_alpha_bars(dcfg['steps'], DEVICE, dcfg['terminal_alpha_min'])
        clock = time.monotonic()
        for epoch in range(start, target_epochs):
            model.train()
            permutation = rng.permutation(len(ftrain))
            losses = []
            optimizer.zero_grad(set_to_none=True)
            batches = np.array_split(permutation, math.ceil(len(permutation) / dcfg['batch_size']))
            for step, batch in enumerate(batches):
                trial = rng.integers(0, 4, len(batch))
                x0 = residual[batch, trial].float().to(DEVICE)
                vision = ftrain[batch].to(DEVICE)
                context = context_train[batch].to(DEVICE)
                tindex = torch.randint(len(bars), (len(batch),), device=DEVICE)
                noise = torch.randn_like(x0)
                noisy = diffuse(x0, tindex, bars, noise)
                t = tindex.float() / max(len(bars) - 1, 1)
                # 10% condition dropout supplies an explicit unconditional comparison.
                conditional = bool(torch.rand(()) >= .1)
                with torch.autocast(DEVICE.type, enabled=DEVICE.type == 'cuda'):
                    prediction = model(noisy, t, vision, context, use_condition=conditional)
                    loss = F.mse_loss(prediction.float(), x0)
                    spatial_weight = dcfg.get('spatial_loss_weight', 0.)
                    if spatial_weight:
                        with torch.autocast(DEVICE.type, enabled=False):
                            scale = cond['residual_std'].float().to(DEVICE)
                            offset = cond['residual_mu'].float().to(DEVICE) + mean_train[batch].to(DEVICE)
                            predicted_eeg = ae.decoder(prediction.float() * scale + offset)
                            target_eeg = ae.decoder(x0 * scale + offset).detach()
                            pc = predicted_eeg - predicted_eeg.mean(-1, keepdim=True)
                            tc = target_eeg - target_eeg.mean(-1, keepdim=True)
                            cov_p = pc @ pc.transpose(-1, -2) / 249
                            cov_t = tc @ tc.transpose(-1, -2) / 249
                            spatial = (1 - F.cosine_similarity(cov_p.flatten(1), cov_t.flatten(1))).mean()
                        loss = loss + spatial_weight * spatial
                    loss = loss / dcfg['gradient_accumulation']
                scaler.scale(loss).backward()
                if (step + 1) % dcfg['gradient_accumulation'] == 0 or step + 1 == len(batches):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()) * dcfg['gradient_accumulation'])
            row = {'epoch': epoch + 1, 'train_x0_mse': float(np.mean(losses)),
                   'elapsed_seconds': round(time.monotonic() - clock, 1)}
            if (epoch + 1) % dcfg['validation_every'] == 0 or epoch + 1 == target_epochs:
                metrics = validation_score(model, ae, cond, fval, zval, val, cfg, epoch + 1, seed)
                row.update({'val_' + k: v for k, v in metrics.items() if k != 'epoch'})
                if metrics['rmse'] < best - 1e-5:
                    best, bad = metrics['rmse'], 0
                    torch.save({'state_dict': model.state_dict(), 'epoch': epoch + 1,
                                'seed': seed, 'val_rmse': best, 'config': dcfg}, bestfile)
                else:
                    bad += 1
            history.append(row)
            save_json(historyfile, history)
            torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scaler': scaler.state_dict(), 'epoch': epoch + 1, 'seed': seed}, lastfile)
            print('DIFFUSION', seed, row, flush=True)
            if bad >= dcfg['patience']:
                break
        results.append({'seed': seed, 'best_val_rmse': best,
                        'epochs': history[-1]['epoch'] if history else 0, 'best_checkpoint': str(bestfile)})
    save_json(out / 'training_summary.json', results)
    return results


def load_diffusion(cfg, out, seed=None):
    if seed is None:
        summaries = json.loads((out / 'training_summary.json').read_text())
        seed = min(summaries, key=lambda x: x['best_val_rmse'])['seed']
    checkpoint = torch.load(out / f'diffusion_seed{seed}_best.pt', map_location='cpu', weights_only=False)
    model = ImageLatentDenoiser(width=cfg['diffusion']['width']).to(DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), seed


def evaluate(cfg, out, val, fval, ae, cond, model, model_seed, *, draw_count=None):
    draw_count = draw_count or cfg['evaluation']['draws_per_image']
    indices = cfg['evaluation']['fixed_val_indices']
    features = fval[indices]
    shuffled = features.roll(1, 0)
    real = torch.from_numpy(np.asarray(val.eeg[np.asarray(val.image_indices)[indices]], dtype=np.float32))
    truth_mean = real.mean(1)
    baseline = cond['eeg_mean'].expand_as(truth_mean)
    ridge = ridge_predict(cond['eeg_ridge'], features).reshape(-1, 63, 250)
    latent_mean = ridge_predict(cond['latent_ridge'], features).reshape(-1, 64, 63).to(DEVICE)
    with torch.no_grad():
        latent_ridge = ae.decoder(latent_mean).cpu()
    draws = {name: [] for name in ('correct', 'shuffled', 'unconditional')}
    trace = {}
    for i in range(draw_count):
        for name, x, active in (('correct', features, True), ('shuffled', shuffled, True),
                                ('unconditional', features, False)):
            y, records = generate_batch(model, ae, cond, x, cfg, 4010 + i,
                                        use_condition=active, trace=i == 0)
            draws[name].append(y)
            if i == 0:
                trace[name] = records
    draws = {k: torch.stack(v, 1) for k, v in draws.items()}
    save_json(out / f'sampling_trace_seed{model_seed}.json', trace)
    rows = []
    for name, predictions in list(draws.items()) + [
            ('train_mean', baseline[:, None]), ('clip_ridge', ridge[:, None]),
            ('latent_ridge', latent_ridge[:, None])]:
        for target, prediction, truth in (
                ('single_trial', predictions[:, 0], real[:, 0]),
                ('stimulus_mean', predictions.mean(1), truth_mean)):
            values = summarize(waveform_rows(prediction, truth, baseline))
            rows.append({'model_seed': model_seed, 'condition': name, 'target': target,
                         'stimuli': len(indices), 'draws': predictions.shape[1], **values})
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(out / 'fixed_val_eeg.npz', real=real.numpy(),
                        correct=draws['correct'].numpy(), shuffled=draws['shuffled'].numpy(),
                        unconditional=draws['unconditional'].numpy(),
                        image_indices=np.asarray(val.image_indices)[indices],
                        image_paths=np.asarray([str(val.images[val.image_indices[i], 0]) for i in indices]))
    ref = cond['train_reference']; stats = signal_stats(draws['correct'])
    correct_mean = next(r for r in rows if r['condition'] == 'correct' and r['target'] == 'stimulus_mean')
    comparators = {r['condition']: r for r in rows if r['target'] == 'stimulus_mean'}
    limits = cfg['evaluation']['g0']
    g0_checks = {
        'finite': stats['finite'],
        'amplitude': stats['abs_q99'] <= limits['waveform_abs_q99_max_train_ratio'] * ref['abs_q99'],
        'variance_low': stats['std'] ** 2 >= limits['waveform_variance_ratio_min'] * ref['variance'],
        'variance_high': stats['std'] ** 2 <= limits['waveform_variance_ratio_max'] * ref['variance'],
        'psd': correct_mean['psd_log10_mae_2_30'] <= limits['psd_log10_mae_max'],
        'spatial': correct_mean['spatial_cov_cosine'] >= limits['spatial_cov_cosine_min'],
        'diversity': stats['repeat_variance'] >= limits['generated_repeat_variance_min']}
    g1_checks = {name: correct_mean['rmse'] < comparators[name]['rmse']
                 for name in ('shuffled', 'unconditional', 'train_mean', 'clip_ridge')}
    acceptance = {'model_seed': model_seed, 'g0': all(g0_checks.values()), 'g0_checks': g0_checks,
                  'g1': all(g1_checks.values()), 'g1_checks': g1_checks,
                  'generated_signal_stats': stats, 'train_reference': ref,
                  'scope': 'fixed E04 Val subset; whitened unitless; exploratory due to upstream MVNN'}
    save_json(out / 'acceptance.json', acceptance)
    return rows, acceptance


@torch.no_grad()
def evaluate_cohort(cfg, out, val, fval, ae, cond, *, n=256, draws=4):
    """Larger deterministic E04 Val audit across all three trained seeds."""
    positions = torch.linspace(0, len(fval) - 1, n).round().long()
    features = fval[positions]
    shuffled = features.roll(1, 0)
    truth = torch.from_numpy(np.asarray(val.eeg[np.asarray(val.image_indices)[positions.numpy()]], dtype=np.float32))
    baseline = cond['eeg_mean'].expand(n, -1, -1)
    ridge = ridge_predict(cond['eeg_ridge'], features).reshape(-1, 63, 250)
    rows = []
    for model_seed in cfg['diffusion']['seeds']:
        model, _ = load_diffusion(cfg, out, model_seed)
        generated = {}
        for name, source, active in (('correct', features, True),
                                     ('shuffled', shuffled, True),
                                     ('unconditional', features, False)):
            samples = []
            for draw in range(draws):
                parts = []
                for chunk in source.split(cfg['evaluation']['batch_images']):
                    eeg, _ = generate_batch(model, ae, cond, chunk, cfg, 77101 + draw,
                                            use_condition=active)
                    parts.append(eeg)
                samples.append(torch.cat(parts))
            generated[name] = torch.stack(samples, 1)
        for name, predictions in list(generated.items()) + [
                ('train_mean', baseline[:, None]), ('clip_ridge', ridge[:, None])]:
            for target, pred, actual in (('single_trial', predictions[:, 0], truth[:, 0]),
                                         ('stimulus_mean', predictions.mean(1), truth.mean(1))):
                rows.append({'model_seed': model_seed, 'condition': name, 'target': target,
                             'stimuli': n, 'draws': predictions.shape[1],
                             **summarize(waveform_rows(pred, actual, baseline))})
        print('COHORT', model_seed, [r for r in rows if r['model_seed'] == model_seed and r['target'] == 'stimulus_mean'], flush=True)
    with (out / 'metrics_val256.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows


@torch.no_grad()
def diagnose_timesteps(cfg, out, val, fval, ae, cond, model, model_seed):
    indices = cfg['evaluation']['fixed_val_indices']
    features = fval[indices].to(DEVICE)
    real = torch.as_tensor(np.asarray(val.eeg[np.asarray(val.image_indices)[indices], 0],
                                      dtype=np.float32), device=DEVICE)
    real_latent = ae.encoder(real)
    mean, context = latent_context(cond, features)
    x0 = (real_latent - mean - cond['residual_mu'].float().to(DEVICE)) / cond['residual_std'].float().to(DEVICE)
    bars = cosine_alpha_bars(cfg['diffusion']['steps'], DEVICE, cfg['diffusion']['terminal_alpha_min'])
    generator = torch.Generator(device=DEVICE).manual_seed(20261127)
    noise = torch.randn(x0.shape, device=DEVICE, generator=generator)
    rows = []
    for step in range(len(bars)):
        index = torch.full((len(x0),), step, device=DEVICE, dtype=torch.long)
        noisy = diffuse(x0, index, bars, noise)
        time_input = index.float() / max(len(bars) - 1, 1)
        prediction = model(noisy, time_input, features, context)
        estimated_noise = (noisy - bars[step].sqrt() * prediction) / (1 - bars[step]).sqrt()
        rows.append({'step': step, 'alpha_bar': float(bars[step]),
                     'noisy_std': float(noisy.std()), 'predicted_x0_std': float(prediction.std()),
                     'x0_mse': float(F.mse_loss(prediction, x0)),
                     'predicted_noise_mse': float(F.mse_loss(estimated_noise, noise))})
    generated, trace = generate_batch(model, ae, cond, features, cfg, 4010, trace=True)
    sampled_residual, _ = sample_ddim(model, features, context, bars, seed=4010,
                                      sample_steps=cfg['diffusion']['sample_steps'],
                                      clip_x0=cfg['diffusion']['clip_x0'])
    generated_latent = (sampled_residual * cond['residual_std'].float().to(DEVICE)
                        + cond['residual_mu'].float().to(DEVICE) + mean)
    result = {'model_seed': model_seed, 'real_latent_abs_q99': float(torch.quantile(real_latent.abs().flatten(), .99)),
              'generated_latent_abs_q99': float(torch.quantile(generated_latent.abs().flatten(), .99)),
              'real_normalized_residual_abs_q99': float(torch.quantile(x0.abs().flatten(), .99)),
              'generated_eeg_abs_q99': float(torch.quantile(generated.abs().flatten(), .99)),
              'forward_prediction': rows, 'reverse_sample': trace}
    save_json(out / f'timestep_diagnostics_seed{model_seed}.json', result)
    return result


def visualize(cfg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    data = np.load(out / 'fixed_val_eeg.npz')
    plots = out / 'plots'; plots.mkdir(exist_ok=True)
    real = data['real'].mean(1)
    generated = data['correct'].mean(1)
    timeaxis = np.arange(250) / 250
    for i in range(8):
        y, z = real[i], generated[i]
        extent = max(np.quantile(np.abs(np.stack((y, z))), .995), .01)
        fig, axes = plt.subplots(7, 9, figsize=(22, 15), sharex=True, sharey=True)
        for channel, ax in enumerate(axes.flat):
            ax.plot(timeaxis, y[channel], linewidth=.6, label='real')
            ax.plot(timeaxis, z[channel], linewidth=.6, label='generated', alpha=.8)
            ax.set_ylim(-extent, extent); ax.set_title(f'Ch {channel+1}', fontsize=7)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'Val fixed {i}: 63 channels, whitened unitless')
        fig.tight_layout(); fig.savefig(plots / f'val_{i:02d}_63ch.png', dpi=110); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13, 14))
        offset = 2.5 * extent
        for channel in range(63):
            ax.plot(timeaxis, y[channel] + channel * offset, color='black', linewidth=.45)
            ax.plot(timeaxis, z[channel] + channel * offset, color='tab:orange', linewidth=.45)
        ax.set(xlabel='Seconds', ylabel='Channel (same whitened scale)', title=f'Val {i}: stacked real and generated')
        fig.savefig(plots / f'val_{i:02d}_stacked.png', dpi=100); plt.close(fig)
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        for c in range(63):
            axes[0].plot(timeaxis, y[c], color='black', alpha=.12, linewidth=.5)
            axes[1].plot(timeaxis, z[c], color='tab:orange', alpha=.12, linewidth=.5)
        for ax, title in zip(axes, ('Real', 'Generated')):
            ax.set_ylim(-extent, extent); ax.set_title(title); ax.set_ylabel('Whitened unit')
        axes[-1].set_xlabel('Seconds')
        fig.tight_layout(); fig.savefig(plots / f'val_{i:02d}_butterfly.png', dpi=110); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 4))
        for signal, label in ((y, 'real'), (z, 'generated')):
            power = np.abs(np.fft.rfft(signal * np.hanning(250), axis=-1)) ** 2
            ax.plot(np.fft.rfftfreq(250, .004), power.mean(0), label=label)
        ax.set(xlim=(0, 40), yscale='log', xlabel='Hz', ylabel='Power (whitened unit²)', title=f'Val {i}: PSD')
        ax.legend(); fig.tight_layout(); fig.savefig(plots / f'val_{i:02d}_psd.png', dpi=110); plt.close(fig)
    fig, axes = plt.subplots(8, 3, figsize=(16, 24))
    for i in range(8):
        with Image.open(path(cfg['image_root']) / str(data['image_paths'][i])) as picture:
            axes[i, 0].imshow(picture.convert('RGB'))
        axes[i, 0].axis('off')
        color_limit = max(float(np.quantile(np.abs(np.stack((real[i], generated[i]))), .995)), .01)
        axes[i, 1].imshow(real[i], aspect='auto', cmap='RdBu_r', vmin=-color_limit, vmax=color_limit)
        axes[i, 2].imshow(generated[i], aspect='auto', cmap='RdBu_r', vmin=-color_limit, vmax=color_limit)
        axes[i, 1].set_title(f'{i}: real mean'); axes[i, 2].set_title(f'{i}: generated mean')
    fig.suptitle('Fixed E04 Val images and 63x250 whitened EEG', y=.998)
    fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(plots / 'image_eeg_summary.png', dpi=120); plt.close(fig)
    histories = sorted(out.glob('diffusion_seed*_history.json'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for file in histories:
        records = json.loads(file.read_text()); label = file.stem.split('_')[2]
        axes[0].plot([r['epoch'] for r in records], [r['train_x0_mse'] for r in records], label=label)
        val_records = [r for r in records if 'val_rmse' in r]
        axes[1].plot([r['epoch'] for r in val_records], [r['val_rmse'] for r in val_records], label=label)
    for ax, title in zip(axes, ('Train normalized x0 MSE', 'Val generated EEG RMSE')):
        ax.set(xlabel='Epoch', title=title); ax.legend()
    fig.tight_layout(); fig.savefig(plots / 'training_curves.png', dpi=120); plt.close(fig)


def feature_from_image(cfg, image):
    import open_clip
    from PIL import Image
    from torchvision import transforms
    from base.inpating_data import FoveaBlur
    model, _, _ = open_clip.create_model_and_transforms('RN50', pretrained='openai')
    model = model.to(DEVICE).eval()
    picture = Image.open(image).convert('RGB').resize((224, 224))
    blurred = FoveaBlur(224, 224, 51, 'exp', system_g=3)(picture)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
    with torch.no_grad():
        return F.normalize(model.encode_image(transform(blurred).unsqueeze(0).to(DEVICE)).float(), dim=-1).cpu()


def main():
    parser = argparse.ArgumentParser(description='DPEEG V4.0 formal Image-to-EEG')
    parser.add_argument('--mode', choices=['train_ae', 'train_diffusion', 'train', 'evaluate', 'evaluate_cohort', 'diagnose', 'generate', 'generate_batch', 'visualize'], required=True)
    parser.add_argument('--subject', default='sub-08')
    parser.add_argument('--config', default='configs/eeg/v4.yaml')
    parser.add_argument('--image'); parser.add_argument('--images_file')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--draws', type=int, default=1)
    parser.add_argument('--force_ae', action='store_true')
    parser.add_argument('--max_epochs', type=int)
    args = parser.parse_args()
    cfg, out = config_and_dir(args)
    if args.mode == 'visualize':
        visualize(cfg, out); return
    if args.mode in ('generate', 'generate_batch'):
        ae = load_ae(out)
        cond = torch.load(out / 'conditioning.pt', map_location='cpu', weights_only=False)
        model, model_seed = load_diffusion(cfg, out)
        paths = [args.image] if args.mode == 'generate' else [x.strip() for x in Path(args.images_file).read_text().splitlines() if x.strip()]
        if not all(paths):
            parser.error('image path(s) required')
        features = torch.cat([feature_from_image(cfg, name) for name in paths])
        results = [generate_batch(model, ae, cond, features, cfg, args.seed + i)[0].numpy() for i in range(args.draws)]
        file = out / f'generated_seed{args.seed}.npz'
        np.savez_compressed(file, eeg=np.stack(results, 1), image_paths=np.asarray(paths), model_seed=model_seed)
        print(file, 'shape', np.stack(results, 1).shape, flush=True)
        return
    train, val = load_data(cfg)
    ftrain, fval = load_features(cfg, train, val)
    if args.mode in ('train_ae', 'train'):
        train_ae(cfg, out, train, val, force=args.force_ae)
        if args.mode == 'train_ae': return
    ae = load_ae(out)
    for parameter in ae.parameters():
        parameter.requires_grad_(False)
    if args.mode in ('train_diffusion', 'train'):
        cond, ztrain, zval = prepare_conditioning(cfg, out, train, val, ftrain, fval, ae)
        train_diffusion(cfg, out, train, val, ftrain, fval, ae, cond, ztrain, zval, max_epochs=args.max_epochs)
    if args.mode in ('evaluate', 'train'):
        cond = torch.load(out / 'conditioning.pt', map_location='cpu', weights_only=False)
        model, seed = load_diffusion(cfg, out)
        _, acceptance = evaluate(cfg, out, val, fval, ae, cond, model, seed)
        print('ACCEPTANCE', acceptance, flush=True)
        visualize(cfg, out)
    if args.mode == 'evaluate_cohort':
        cond = torch.load(out / 'conditioning.pt', map_location='cpu', weights_only=False)
        evaluate_cohort(cfg, out, val, fval, ae, cond)
    if args.mode == 'diagnose':
        cond = torch.load(out / 'conditioning.pt', map_location='cpu', weights_only=False)
        model, seed = load_diffusion(cfg, out)
        diagnose_timesteps(cfg, out, val, fval, ae, cond, model, seed)


if __name__ == '__main__':
    main()
