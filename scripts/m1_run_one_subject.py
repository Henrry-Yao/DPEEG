"""Run the frozen M1 recipe for one THINGS-EEG2 subject at a time.

Train, freeze, and Test are separate commands. Completed stages are reused;
partial stages are never overwritten automatically.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = tuple(f'sub-{i:02d}' for i in (1, 2, 3, 4, 5, 6, 7, 10))
SEEDS = (20261129, 20261130, 20261201)
PYTHON = sys.executable


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def invoke(script, *options):
    command = [PYTHON, str(ROOT / 'scripts' / script), *map(str, options)]
    print('RUN', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def complete(directory, status, subject=None):
    summary = directory / 'summary.json'
    if not summary.is_file():
        return False
    result = json.loads(summary.read_text())
    allowed = (status,) if isinstance(status, str) else status
    if result.get('status') not in allowed:
        return False
    if subject is not None and result.get('subject') != subject:
        return False
    return True


def run_stage(directory, status, script, *options, subject=None):
    if complete(directory, status, subject):
        print('SKIP complete', directory, flush=True)
        return
    if directory.exists():
        raise FileExistsError(f'partial or conflicting stage: {directory}; inspect it before resuming')
    invoke(script, *options)
    if not complete(directory, status, subject):
        raise RuntimeError(f'stage did not produce expected summary: {directory}')


def paths(subject):
    base = ROOT / 'expresult/M1_subjects' / subject
    vae = base / 'vae/checkpoints/V2_best.pt'
    mapper = base / 'mapper/checkpoints/mapper_best.pt'
    diffusion = {seed: base / f'diffusion/checkpoints/diffusion_seed{seed}_best.pt'
                 for seed in SEEDS}
    vit = ROOT / 'expresult/M1.3/pretrained/ViT-L-14.pt'
    return base, vae, mapper, diffusion, vit


def preflight(subject, base):
    result = base / 'preflight.json'
    if result.exists():
        record = json.loads(result.read_text())
        if record.get('subject') != subject or record.get('status') != 'train_val_compatible':
            raise ValueError('prior preflight result differs: ' + str(result))
        print('SKIP complete', result, flush=True)
        return
    invoke('m1_subject_preflight.py', '--subject', subject, '--output', result)


def cache_manifest():
    existing = ROOT / 'expresult/M1.7/sub-09/vit_cache/cache_manifest.json'
    shared = ROOT / 'expresult/M1_subjects/shared_vit_cache/cache_manifest.json'
    if existing.is_file():
        return existing
    if not shared.is_file():
        if shared.parent.exists():
            raise FileExistsError('incomplete shared ViT cache: ' + str(shared.parent))
        invoke('m1_cache_vit_tokens.py', '--output', shared.parent)
    return shared


def train(subject):
    base, vae, mapper, diffusion, vit = paths(subject)
    preflight(subject, base)
    run_stage(base / 'vae', 'trained_val_selected', 'm1_train_subject_vae.py',
              '--subject', subject, '--output', base / 'vae',
              '--max-total-epochs', 100, '--seed', 20261127, subject=subject)
    cache = cache_manifest()
    run_stage(base / 'mapper', ('completed_val_early_stop', 'completed_max_epochs'), 'm1_train_mapper_cached.py',
              '--subject', subject, '--vae-checkpoint', vae,
              '--cache-manifest', cache, '--output', base / 'mapper')
    run_stage(base / 'mapper_eval', 'exploratory_val_image_condition_evaluation',
              'm1_eval_mapper_cached.py', '--subject', subject,
              '--vae-checkpoint', vae, '--mapper-checkpoint', mapper,
              '--cache-manifest', cache, '--output', base / 'mapper_eval', subject=subject)
    run_stage(base / 'diffusion', 'trained_exploratory_Val_selected',
              'm1_train_residual_diffusion.py', '--subject', subject,
              '--output', base / 'diffusion', '--vae-checkpoint', vae,
              '--mapper-checkpoint', mapper, '--vit-checkpoint', vit)
    if not all(path.is_file() for path in diffusion.values()):
        raise FileNotFoundError('one or more diffusion seed checkpoints are missing')
    print('TRAIN COMPLETE', subject, 'Next: --phase freeze, then --phase test', flush=True)


def freeze(subject):
    base, vae, mapper, diffusion, vit = paths(subject)
    if not (complete(base / 'vae', 'trained_val_selected', subject)
            and complete(base / 'mapper', ('completed_val_early_stop', 'completed_max_epochs'))
            and complete(base / 'diffusion', 'trained_exploratory_Val_selected')):
        raise ValueError('complete Train/Val stages are required before freezing Test protocol')
    template = json.loads((ROOT / 'configs/eeg/dpeeg_v4_m1_sub09_test_protocol.json').read_text())
    template['name'] = f'M1 subject expansion {subject} official Test exploratory evaluation'
    template['subject'] = subject
    test = ROOT.parent / 'data/things-eeg/Preprocessed_data_250Hz_whiten' / subject / 'test.pt'
    template['test']['path'] = f'../data/things-eeg/Preprocessed_data_250Hz_whiten/{subject}/test.pt'
    template['test']['sha256'] = checksum(test)
    for name, path in (('vae', vae), ('mapper', mapper), ('vit', vit)):
        template['weights'][name] = {'path': path.relative_to(ROOT).as_posix(),
                                      'sha256': checksum(path)}
    for seed, path in diffusion.items():
        template['weights']['diffusion'][str(seed)] = {
            'path': path.relative_to(ROOT).as_posix(), 'sha256': checksum(path)}
    protocol = base / 'test_protocol.json'
    content = json.dumps(template, indent=2, ensure_ascii=False) + '\n'
    if protocol.exists():
        if protocol.read_text() != content:
            raise ValueError('frozen Test protocol differs; refusing to overwrite ' + str(protocol))
        print('SKIP matching frozen protocol', protocol, flush=True)
        return
    protocol.write_text(content)
    print('FROZEN', protocol, 'sha256', checksum(protocol), flush=True)


def test(subject):
    base, vae, mapper, diffusion, vit = paths(subject)
    protocol = base / 'test_protocol.json'
    if not protocol.is_file():
        raise FileNotFoundError('freeze protocol before Test: ' + str(protocol))
    for seed, checkpoint in diffusion.items():
        output = base / f'test80_seed{seed}'
        run_stage(output, 'exploratory_previously_viewed_official_test_80_draw_evaluation',
                  'm1_test_80_evaluate.py', '--subject', subject,
                  '--protocol', protocol, '--diffusion-checkpoint', checkpoint,
                  '--mapper-checkpoint', mapper, '--vae-checkpoint', vae,
                  '--vit-checkpoint', vit, '--output', output, '--draws', 80,
                  '--sample-steps', 20, '--batch', 8, '--noise-seed', 20261129,
                  subject=subject)
    output = base / 'test80_aggregate'
    run_stage(output, 'complete_exploratory_subject_official_test_80_draw',
              'm1_aggregate_subject_test_80.py', '--protocol', protocol,
              '--seed-runs', *(base / f'test80_seed{seed}' for seed in SEEDS),
              '--output', output, subject=subject)
    print('TEST COMPLETE', subject, output / 'summary.json', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', choices=SUBJECTS, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train', 'freeze', 'test'), required=True)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args.subject, paths(args.subject)[0])
    elif args.phase == 'train':
        train(args.subject)
    elif args.phase == 'freeze':
        freeze(args.subject)
    else:
        test(args.subject)


if __name__ == '__main__':
    main()
