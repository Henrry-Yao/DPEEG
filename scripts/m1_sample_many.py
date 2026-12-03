"""Image-only M1.5 inference: 1–80 draws, saving only first and running means."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eeg_pipeline.m1_generation import M1ImageToEEG
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from scripts.m1_generate import load_mapper,load_diffusion


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image',action='append',required=True)
    ap.add_argument('--image-root',type=Path,required=True)
    ap.add_argument('--vit-checkpoint',type=Path,required=True)
    ap.add_argument('--vae-checkpoint',type=Path,required=True)
    ap.add_argument('--mapper-checkpoint',type=Path,required=True)
    ap.add_argument('--diffusion-checkpoint',type=Path)
    ap.add_argument('--draws',type=int,default=80)
    ap.add_argument('--sample-steps',type=int,default=50)
    ap.add_argument('--seed',type=int,default=20261129)
    ap.add_argument('--subject',default='sub-08')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if not 1<=args.draws<=80 or len(args.image)>8 or args.subject not in tuple(f'sub-{i:02d}' for i in range(1,11)):
        raise ValueError('supports 1–80 draws of up to eight subject images')
    if args.draws>1 and args.diffusion_checkpoint is None:
        raise ValueError('multiple independent draws require trained diffusion')
    if args.output.exists():raise FileExistsError(args.output)
    start=time.perf_counter()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    vae_meta=torch.load(args.vae_checkpoint,map_location='cpu',weights_only=False)
    if vae_meta.get('subject',args.subject)!=args.subject:
        raise ValueError('VAE checkpoint belongs to a different subject')
    mapper_meta=torch.load(args.mapper_checkpoint,map_location='cpu',weights_only=False)
    if mapper_meta.get('subject',args.subject)!=args.subject:
        raise ValueError('Mapper checkpoint belongs to a different subject')
    if args.diffusion_checkpoint is not None:
        diffusion_meta=torch.load(args.diffusion_checkpoint,map_location='cpu',weights_only=False)
        if diffusion_meta.get('subject',args.subject)!=args.subject:
            raise ValueError('diffusion checkpoint belongs to a different subject')
    vae,_=load_m1_vae(args.vae_checkpoint,vae_meta['channel_names'],device)
    visual=FrozenViTL14Tokens(args.vit_checkpoint,device)
    mapper=load_mapper(args.mapper_checkpoint,args.vae_checkpoint,args.vit_checkpoint,device)
    diffusion=schedule=mean=std=None
    if args.diffusion_checkpoint is not None:
        diffusion,schedule,mean,std=load_diffusion(args.diffusion_checkpoint,
                                                   args.mapper_checkpoint,device)
    system=M1ImageToEEG(visual,mapper,vae,diffusion,schedule,mean,std)
    tokens=system.visual_tokens_from_paths(args.image,args.image_root)
    if tokens.shape!=(len(args.image),257,768):
        raise ValueError('invalid extracted visual tokens')
    counts=[count for count in (1,2,4,8,16,32,40,80) if count<=args.draws]
    if counts[-1]!=args.draws:counts.append(args.draws)
    total=None;total_squares=None;first=None;curves=[]
    with torch.no_grad():
        for draw in range(args.draws):
            eeg=system.generate_from_tokens(tokens,seed=args.seed+draw,
                                            sample_steps=args.sample_steps)[:,0].float()
            if not torch.isfinite(eeg).all():
                raise FloatingPointError('nonfinite generated EEG')
            if total is None:
                total=torch.zeros_like(eeg,dtype=torch.float64)
                total_squares=torch.zeros_like(total)
                first=eeg.cpu().numpy()
            total+=eeg.double()
            total_squares+=eeg.double().square()
            if draw+1 in counts:
                curves.append((total/(draw+1)).float().cpu().numpy())
    final_mean=(total/args.draws).float().cpu().numpy()
    trial_variance=(total_squares/args.draws-(total/args.draws).square()).clamp_min(0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,first_eeg=first,mean_eeg=final_mean,
                        mean_at_counts=np.stack(curves),counts=np.asarray(counts),
                        generated_variance_mean=float(trial_variance.mean()),
                        image_paths=np.asarray(args.image),
                        channel_names=np.asarray(vae_meta['channel_names']),
                        times_seconds=np.arange(250,dtype=np.float32)/250,
                        unit='whitened_unitless',subject=args.subject,
                        draws=args.draws,seed=args.seed,
                        diffusion_checkpoint=str(args.diffusion_checkpoint) if args.diffusion_checkpoint else '')
    print(json.dumps({'output':str(args.output.resolve()),
                      'first_shape':list(first.shape),'mean_shape':list(final_mean.shape),
                      'draws':args.draws,'counts':counts,
                      'generated_variance_mean':float(trial_variance.mean()),
                      'target_EEG_used':False,'seconds':time.perf_counter()-start}),flush=True)


if __name__=='__main__':main()
