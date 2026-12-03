"""M1.4 three-seed conditional residual diffusion on E04 Train/Val.

The mapper and VAE are frozen. Visual tokens and EEG latents are computed in
memory only. No Test/Holdout EEG or full visual-token cache is accessed.
"""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, EXPECTED_SPLIT_SHA, LABEL
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from models.m1_residual_diffusion import ConditionalResidualDenoiser, DiffusionSchedule, ddim_sample
from scripts.m1_cache_vit_tokens import Images


def checksum(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def prepare_split(split,visual,mapper,vae,image_root,device,batch_size,limit=None):
    ids=split.image_indices[:limit]
    paths=[str(split.images[i,0]) for i in ids]
    for i,path in zip(ids,paths):
        if any(str(item)!=path for item in split.images[i]):
            raise ValueError('four trials have mismatched image paths')
    loader=DataLoader(Images(image_root,paths,visual.preprocess),batch_size=batch_size,
                      shuffle=False,num_workers=2,pin_memory=device.type=='cuda')
    image_mu=[];pooled=[];real_mu=[]
    position=0
    for pixels in loader:
        count=len(pixels)
        tokens=visual(pixels).half()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            mapped=mapper(tokens)
        eeg=torch.as_tensor(split.eeg[ids[position:position+count]],dtype=torch.float32,
                            device=device).reshape(-1,1,63,250)
        mu,_=vae.encode(eeg)
        image_mu.append(mapped.float().cpu().half())
        pooled.append(tokens.float().mean(1).cpu().half())
        real_mu.append(mu.reshape(count,4,4,16,63).cpu().half())
        position+=count
        if position%1600<count or position==len(ids):
            print(json.dumps({'precompute_split':split.split,'images':position}),flush=True)
    if position!=len(ids):
        raise RuntimeError('incomplete visual/EEG precomputation')
    return {'image_mu':torch.cat(image_mu), 'pooled':torch.cat(pooled),
            'real_mu':torch.cat(real_mu),'ids':ids,'paths':paths}


def loss_on_validation(model,schedule,record,mean,std,device,batch,seed):
    model.eval()
    rng=np.random.default_rng(44551)
    trial=rng.integers(0,4,len(record['ids']))
    noise_generator=torch.Generator(device=device).manual_seed(seed)
    total=0.;elements=0
    with torch.no_grad():
        for start in range(0,len(trial),batch):
            positions=np.arange(start,min(start+batch,len(trial)))
            x=(record['real_mu'][positions,trial[positions]].to(device).float()-
               record['image_mu'][positions].to(device).float()-mean)/std
            context=record['pooled'][positions].to(device).float()
            image_mu=record['image_mu'][positions].to(device).float()
            t=torch.randint(schedule.steps,(len(positions),),device=device,generator=noise_generator)
            noise=torch.randn(x.shape,device=device,generator=noise_generator)
            noisy,target=schedule.noisy(x,t,noise)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                predicted=model(noisy,t,context,image_mu)
            total+=float(F.mse_loss(predicted.float(),target,reduction='sum'))
            elements+=target.numel()
    return total/elements


def run_seed(seed,train,val,mean,std,config,out,device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model=ConditionalResidualDenoiser(**config['model']).to(device)
    schedule=DiffusionSchedule(**config['schedule']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=1e-5)
    rng=np.random.default_rng(seed)
    best=math.inf;best_epoch=0;bad=0;history=[]
    seed_start=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        model.train()
        order=rng.permutation(len(train['ids']))
        trial=rng.integers(0,4,len(order))
        total=0.;count=0
        for start in range(0,len(order),config['batch']):
            positions=order[start:start+config['batch']]
            choices=trial[start:start+config['batch']]
            x=(train['real_mu'][positions,choices].to(device).float()-
               train['image_mu'][positions].to(device).float()-mean)/std
            context=train['pooled'][positions].to(device).float()
            image_mu=train['image_mu'][positions].to(device).float()
            t=torch.randint(schedule.steps,(len(positions),),device=device)
            noisy,target=schedule.noisy(x,t)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                predicted=model(noisy,t,context,image_mu)
                loss=F.mse_loss(predicted.float(),target)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite diffusion loss')
            loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(gradient):
                raise FloatingPointError('nonfinite diffusion gradient')
            optimizer.step()
            total+=float(loss)*len(positions);count+=len(positions)
        validation=loss_on_validation(model,schedule,val,mean,std,device,
                                      config['batch'],seed=91831)
        row={'seed':seed,'epoch':epoch,'train_noise_mse':total/count,
             'val_noise_mse':validation,'elapsed_seconds':time.perf_counter()-seed_start}
        history.append(row)
        with (out/'logs/train.jsonl').open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if validation<best-config['min_delta']:
            best=validation;best_epoch=epoch;bad=0
            ck={'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},
                'subject':config['subject'],
                'model_config':config['model'],'schedule_config':config['schedule'],
                'residual_mean':mean.cpu(),'residual_std':std.cpu(),
                'mapper_sha256':config['mapper_sha256'],
                'vae_sha256':config['vae_sha256'],'vit_sha256':config['vit_sha256'],
                'split_sha256':EXPECTED_SPLIT_SHA,'representation':LABEL,
                'seed':seed,'epoch':epoch,'val_noise_mse':best,
                'conditioning':'pooled ViT tokens plus fixed image mu'}
            torch.save(ck,out/f'checkpoints/diffusion_seed{seed}_best.pt')
        else:
            bad+=1
        if bad>=config['patience']:
            break
    return history,{'seed':seed,'best_epoch':best_epoch,
                    'best_val_noise_mse':best,'epochs_run':len(history),
                    'seconds':time.perf_counter()-seed_start}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--subject',choices=tuple(f'sub-{i:02d}' for i in range(1,11)),default='sub-08')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--vae-checkpoint',type=Path,required=True)
    ap.add_argument('--mapper-checkpoint',type=Path,required=True)
    ap.add_argument('--vit-checkpoint',type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[20261129,20261130,20261201])
    ap.add_argument('--epochs',type=int,default=25)
    ap.add_argument('--patience',type=int,default=5)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    (out/'logs').mkdir(parents=True)
    (out/'figures').mkdir()
    (out/'checkpoints').mkdir()
    start_time=time.perf_counter()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mapper_ck=torch.load(args.mapper_checkpoint,map_location='cpu',weights_only=False)
    if mapper_ck.get('subject',args.subject)!=args.subject:
        raise ValueError('Mapper checkpoint belongs to a different subject')
    if mapper_ck['vae_sha256']!=checksum(args.vae_checkpoint) or mapper_ck['vit_sha256']!=checksum(args.vit_checkpoint):
        raise ValueError('frozen weight provenance mismatch')
    if mapper_ck['split_sha256']!=EXPECTED_SPLIT_SHA or mapper_ck['representation']!=LABEL:
        raise ValueError('mapper data protocol mismatch')
    data=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten'/args.subject/'train.pt'
    split=ROOT/'expresult/E04/split_manifest.csv'
    train=DPEEGProcessedDataset(data,split,'Train')
    val=DPEEGProcessedDataset(data,split,'Val',loaded_data=train.loaded_data)
    vae,vae_meta=load_m1_vae(args.vae_checkpoint,train.channel_names,device)
    if vae_meta.get('subject',args.subject)!=args.subject:
        raise ValueError('VAE checkpoint belongs to a different subject')
    mapper=ImageToEEGMeanLatent(**mapper_ck['model_config']).to(device).eval()
    mapper.load_state_dict(mapper_ck['state_dict'])
    visual=FrozenViTL14Tokens(args.vit_checkpoint,device)
    for module in (vae,mapper):
        module.eval()
        for parameter in module.parameters():parameter.requires_grad_(False)
    image_root=ROOT.parent/'data/things-eeg/Image_set_Resize'
    limit=16 if args.smoke else None
    tr=prepare_split(train,visual,mapper,vae,image_root,device,16,limit)
    va=prepare_split(val,visual,mapper,vae,image_root,device,16,limit)
    del visual,mapper,vae
    if device.type=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    residual=tr['real_mu'].float()-tr['image_mu'].float()[:,None]
    mean=residual.mean((0,1))[None]
    std=residual.std((0,1),unbiased=False).clamp_min(.05)[None]
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise FloatingPointError('invalid Train-only residual normalization')
    config={'subject':args.subject,'representation':LABEL,'split_sha256':EXPECTED_SPLIT_SHA,
            'vae_checkpoint':str(args.vae_checkpoint.resolve()),
            'mapper_checkpoint':str(args.mapper_checkpoint.resolve()),
            'vit_checkpoint':str(args.vit_checkpoint.resolve()),
            'vae_sha256':checksum(args.vae_checkpoint),
            'mapper_sha256':checksum(args.mapper_checkpoint),
            'vit_sha256':checksum(args.vit_checkpoint),
            'model':{'visual_dim':768,'width':32},
            'schedule':{'steps':1000,'beta_start':1e-4,'beta_end':.02},
            'seeds':args.seeds,'epochs':1 if args.smoke else args.epochs,
            'patience':args.patience,'min_delta':1e-4,'batch':args.batch,
            'lr':args.lr,'smoke':args.smoke,
            'target':'single-trial frozen VAE mu minus frozen image mapper mu',
            'residual_stats':'Train-only per latent element, std floored at 0.05',
            'model_selection':'Val fixed-noise epsilon-prediction MSE',
            'G2_prerequisite':'failed in earlier ViT mapper Val evaluation; exploratory continuation explicitly requested'
                if args.subject=='sub-08' else 'evaluate subject-specific Mapper image condition before interpreting diffusion results',
            'holdout_accessed':False}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'command':' '.join(sys.argv),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,
        'seeds':args.seeds},indent=2)+'\n')
    all_rows=[];seed_summaries=[]
    for seed in args.seeds:
        rows,summary=run_seed(seed,tr,va,mean.to(device),std.to(device),config,out,device)
        all_rows.extend(rows);seed_summaries.append(summary)
    with (out/'results.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(all_rows[0]))
        writer.writeheader();writer.writerows(all_rows)
    summary={'status':'smoke_only' if args.smoke else 'trained_exploratory_Val_selected',
             'seeds':seed_summaries,'train_stimuli':len(tr['ids']),
             'val_stimuli':len(va['ids']),
             'train_residual_mean_global':float(mean.mean()),
             'train_residual_std_global':float(std.mean()),
             'seconds':time.perf_counter()-start_time,
             'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
             'waveform_condition_advantage':'not_yet_evaluated',
             'holdout_accessed':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
