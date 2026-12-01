"""M1 stage dispatcher for the existing main.py entry point."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--m1-mode',choices=('train','generate','evaluate','visualize'),required=True)
    parser.add_argument('--stage',choices=('vae','mapper','diffusion'),default='diffusion')
    parser.add_argument('--candidate',action='store_true',
                        help='use the frozen DPEEG V4.0 M1 candidate weights for generation')
    parser.add_argument('--model-seed',choices=('20261129','20261130','20261201'),
                        default='20261129')
    args,forward=parser.parse_known_args()
    root=Path(__file__).resolve().parents[1]
    if not args.candidate and '--model-seed' in sys.argv:
        parser.error('--model-seed requires --candidate')
    if args.candidate:
        if args.m1_mode!='generate':
            parser.error('--candidate is supported for image generation; evaluation and visualization read saved predictions')
        manifest=json.loads((root/'configs/eeg/dpeeg_v4_m1_candidate.json').read_text())
        selected={
            '--vae-checkpoint':manifest['vae']['path'],
            '--mapper-checkpoint':manifest['mapper']['path'],
            '--vit-checkpoint':manifest['visual']['path'],
            '--diffusion-checkpoint':manifest['diffusion'][args.model_seed]['path'],
            '--sample-steps':str(manifest['sampler']['sample_steps']),
            '--draws':str(manifest['sampler']['draws_per_image']),
            '--seed':str(manifest['sampler']['noise_seed'])}
        for record in (manifest['vae'],manifest['mapper'],manifest['visual'],
                       manifest['diffusion'][args.model_seed]):
            path=root/record['path']
            digest=hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda:handle.read(1<<20),b''):
                    digest.update(block)
            if digest.hexdigest()!=record['sha256']:
                raise ValueError(f'M1 candidate weight checksum mismatch: {path}')
        for flag,value in selected.items():
            if flag in forward:
                offset=forward.index(flag)+1
                if offset>=len(forward):
                    parser.error(f'{flag} requires a value')
                supplied=forward[offset]
                if flag.endswith('checkpoint'):
                    matches=Path(supplied).resolve()==root/value
                else:
                    matches=supplied==value
                if not matches:
                    parser.error(f'{flag} differs from the frozen M1 candidate protocol')
                continue
            forward.extend((flag,str(root/value) if flag.endswith('checkpoint') else value))
    if args.m1_mode=='train':
        script={'vae':'m1_continue_vae.py','mapper':'m1_train_mapper.py',
                'diffusion':'m1_train_residual_diffusion.py'}[args.stage]
    else:
        script={'generate':'m1_sample_many.py',
                'evaluate':'m1_evaluate_many.py',
                'visualize':'m1_visualize_many.py'}[args.m1_mode]
    destination=root/'scripts'/script
    if not destination.is_file():
        raise FileNotFoundError(destination)
    os.execv(sys.executable,[sys.executable,str(destination),*forward])


if __name__=='__main__':main()
