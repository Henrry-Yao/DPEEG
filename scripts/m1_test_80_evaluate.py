"""Frozen-weight exploratory official test.pt evaluation, 80 draws per image."""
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
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset,EXPECTED_SPLIT_SHA,LABEL
from eeg_pipeline.m1_metrics import (StreamingGenerationEvaluator,score_rows,
    image_specific_scores,fixed_image_mismatch,score_synchronization_likelihood,
    score_sl_structure_mae)
from eeg_pipeline.m1_vae_interface import load_m1_vae
from eeg_pipeline.m1_visual_tokens import FrozenViTL14Tokens
from eeg_pipeline.m1_visualize import plot_real_first_mean
from models.m1_crossmodal_mapper import ImageToEEGMeanLatent
from models.m1_residual_diffusion import ConditionalResidualDenoiser,DiffusionSchedule,ddim_sample
from scripts.m1_cache_vit_tokens import Images


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):h.update(block)
    return h.hexdigest()


@torch.no_grad()
def extract_tokens(paths,checkpoint,root,device,batch):
    visual=FrozenViTL14Tokens(checkpoint,device)
    loader=DataLoader(Images(root,paths,visual.preprocess),batch_size=batch,
                      shuffle=False,num_workers=2,pin_memory=device.type=='cuda')
    output=[]
    for pixels in loader:
        output.append(visual(pixels).half().cpu())
    del visual
    if device.type=='cuda':torch.cuda.empty_cache()
    return torch.cat(output)


def score_mean(pred,truth,ids,train_mean):
    rows,flags=score_rows(pred,truth,prediction_ids=ids,truth_ids=ids,
                          unit='whitened_unitless',train_mean=train_mean)
    return {**{name:float(value.double().mean()) for name,value in rows.items()},
            'anomalies':flags}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--subject',choices=tuple(f'sub-{i:02d}' for i in range(1,11)),default='sub-08')
    ap.add_argument('--diffusion-checkpoint',type=Path,required=True)
    ap.add_argument('--mapper-checkpoint',type=Path,required=True)
    ap.add_argument('--vae-checkpoint',type=Path,required=True)
    ap.add_argument('--vit-checkpoint',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--draws',type=int,default=80)
    ap.add_argument('--sample-steps',type=int,default=20)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--noise-seed',type=int,default=20261129)
    ap.add_argument('--protocol',type=Path,
                    help='frozen subject protocol; required for non-reference Test evaluation')
    args=ap.parse_args()
    if args.draws!=80 or not 2<=args.sample_steps<=1000:
        raise ValueError('invalid predeclared evaluation size')
    protocol_sha=None
    if args.subject!='sub-08':
        if args.protocol is None:
            raise ValueError('subject official Test requires a frozen protocol file')
        protocol=json.loads(args.protocol.read_text())
        if protocol['subject']!=args.subject or protocol['model_selection_on_test']:
            raise ValueError('subject protocol mismatch')
        sampler=protocol['sampler']
        if (sampler['draws_per_stimulus'],sampler['steps'],sampler['batch_stimuli'],
                sampler['noise_seed'],sampler['clip_x0'])!=(args.draws,args.sample_steps,
                args.batch,args.noise_seed,3.0):
            raise ValueError('sampling settings differ from frozen protocol')
        weights=protocol['weights']
        for name,path in (('vae',args.vae_checkpoint),('mapper',args.mapper_checkpoint),
                          ('vit',args.vit_checkpoint)):
            if path.resolve()!=(ROOT/weights[name]['path']).resolve() or checksum(path)!=weights[name]['sha256']:
                raise ValueError(name+' weight differs from frozen protocol')
        model_seed=next((seed for seed,record in weights['diffusion'].items()
                         if args.diffusion_checkpoint.resolve()==(ROOT/record['path']).resolve()),None)
        if model_seed is None or checksum(args.diffusion_checkpoint)!=weights['diffusion'][model_seed]['sha256']:
            raise ValueError('diffusion weight differs from frozen protocol')
        test_file=(ROOT/protocol['test']['path']).resolve()
        expected_test=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten'/args.subject/'test.pt'
        if test_file!=expected_test or checksum(test_file)!=protocol['test']['sha256']:
            raise ValueError('Test data differs from frozen protocol')
        protocol_sha=checksum(args.protocol)
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    (out/'logs').mkdir(parents=True)
    (out/'figures').mkdir()
    started=time.perf_counter()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(args.diffusion_checkpoint,map_location='cpu',weights_only=False)
    map_ck=torch.load(args.mapper_checkpoint,map_location='cpu',weights_only=False)
    if ck.get('subject',args.subject)!=args.subject or map_ck.get('subject',args.subject)!=args.subject:
        raise ValueError('checkpoint belongs to a different subject')
    if ck['mapper_sha256']!=checksum(args.mapper_checkpoint) or ck['vae_sha256']!=checksum(args.vae_checkpoint):
        raise ValueError('diffusion weights incompatible with mapper or VAE')
    if ck['vit_sha256']!=checksum(args.vit_checkpoint) or map_ck['vit_sha256']!=ck['vit_sha256']:
        raise ValueError('visual checkpoint mismatch')
    if ck['split_sha256']!=EXPECTED_SPLIT_SHA or ck['representation']!=LABEL:
        raise ValueError('data protocol mismatch')
    data=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten'/args.subject/'train.pt'
    manifest=ROOT/'expresult/E04/split_manifest.csv'
    train=DPEEGProcessedDataset(data,manifest,'Train')
    test_data=torch.load(data.with_name('test.pt'),map_location='cpu',weights_only=False)
    test_eeg=np.asarray(test_data['eeg'])
    test_images=np.asarray(test_data['img'])
    if test_eeg.shape!=(200,80,63,250) or test_images.shape!=(200,80):
        raise ValueError('official test EEG/image shape mismatch')
    if list(test_data['ch_names'])!=train.channel_names:
        raise ValueError('official test channel order mismatch')
    if not np.allclose(np.asarray(test_data['times'])[-250:],train.times,atol=1e-6):
        raise ValueError('official test time axis mismatch')
    if not np.isfinite(test_eeg).all() or any(len(set(row))!=1 for row in test_images):
        raise ValueError('nonfinite test EEG or nonidentical repeat image paths')
    ids=list(range(200))
    paths=[str(test_images[i,0]) for i in ids]
    if len(set(paths))!=200:raise ValueError('duplicate test image path')
    wrong_order=fixed_image_mismatch(ids,args.noise_seed)
    visual_tokens=extract_tokens(paths,args.vit_checkpoint,
        ROOT.parent/'data/things-eeg/Image_set_Resize',device,args.batch)
    model=ConditionalResidualDenoiser(**ck['model_config']).to(device).eval()
    model.load_state_dict(ck['state_dict'])
    schedule=DiffusionSchedule(**ck['schedule_config']).to(device)
    mapper=ImageToEEGMeanLatent(**map_ck['model_config']).to(device).eval()
    mapper.load_state_dict(map_ck['state_dict'])
    vae,vae_meta=load_m1_vae(args.vae_checkpoint,train.channel_names,device)
    if vae_meta.get('subject',args.subject)!=args.subject:
        raise ValueError('VAE checkpoint belongs to a different subject')
    mean=ck['residual_mean'].to(device).float()
    std=ck['residual_std'].to(device).float()
    if mean.shape!=(1,4,16,63) or std.shape!=mean.shape or (std<=0).any():
        raise ValueError('invalid Train-only residual normalization')
    truth=torch.as_tensor(test_eeg,dtype=torch.float32)
    truth_mean=truth.mean(1)
    train_sum=torch.zeros(63,250,dtype=torch.float64)
    for start in range(0,len(train.image_indices),64):
        train_sum+=torch.as_tensor(train.eeg[train.image_indices[start:start+64]]).double().sum((0,1))
    train_mean=(train_sum/(len(train.image_indices)*4)).float()
    counts=[k for k in (1,2,4,8,16,32,40,80) if k<=args.draws]
    if counts[-1]!=args.draws:counts.append(args.draws)
    groups=('diffusion_correct','diffusion_wrong','gaussian_residual')
    by_count={name:{k:[] for k in counts} for name in groups}
    first_waveform=None
    sample_sums={name:{} for name in groups}
    variances={name:[] for name in groups}
    deterministic=[]
    for batch_no,start in enumerate(range(0,len(ids),args.batch)):
        stop=min(start+args.batch,len(ids))
        local_ids=ids[start:stop]
        tokens=visual_tokens[start:stop].to(device).float()
        wrong=visual_tokens[wrong_order[start:stop]].to(device).float()
        with torch.no_grad():
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                image_mu=mapper(tokens).float()
                wrong_mu=mapper(wrong).float()
            deterministic.append(vae.decode(image_mu)[:,0].float().cpu())
        evaluators={name:StreamingGenerationEvaluator(truth[start:stop],local_ids,
                    expected_draws=args.draws,unit='whitened_unitless',
                    train_mean=train_mean) for name in groups}
        running={name:torch.zeros(stop-start,63,250,dtype=torch.float64) for name in groups}
        chunks={name:[] for name in groups}
        for draw in range(args.draws):
            seed=args.noise_seed+100003*batch_no+draw
            with torch.no_grad():
                generator=torch.Generator(device=device).manual_seed(seed)
                residual=ddim_sample(model,schedule,tokens,image_mu,args.sample_steps,generator,
                                     clip_x0=3.)
                generator_wrong=torch.Generator(device=device).manual_seed(seed)
                wrong_residual=ddim_sample(model,schedule,wrong,wrong_mu,args.sample_steps,
                                            generator_wrong,clip_x0=3.)
                gaussian_noise=torch.randn(residual.shape,device=device,
                            generator=torch.Generator(device=device).manual_seed(seed))
                waves={
                    'diffusion_correct':vae.decode(image_mu+residual*std+mean)[:,0].float().cpu(),
                    'diffusion_wrong':vae.decode(wrong_mu+wrong_residual*std+mean)[:,0].float().cpu(),
                    'gaussian_residual':vae.decode(image_mu+gaussian_noise*std+mean)[:,0].float().cpu()}
            for name,wave in waves.items():
                if not torch.isfinite(wave).all():raise FloatingPointError('nonfinite generated waveform')
                if name=='diffusion_correct' and start==0 and draw==0:
                    first_waveform=wave[0].numpy().copy()
                chunks[name].append(wave)
                running[name]+=wave.double()
                if draw+1 in counts:
                    by_count[name][draw+1].append((running[name]/(draw+1)).float().clone())
                if len(chunks[name])==8 or draw+1==args.draws:
                    evaluators[name].update(torch.stack(chunks[name],dim=1))
                    chunks[name]=[]
        for name,evaluator in evaluators.items():
            final=evaluator.finalize()
            n=stop-start
            for metric,value in final['generated_sample_vs_true_mean'].items():
                if isinstance(value,(int,float)) and metric!='n':
                    sample_sums[name][metric]=sample_sums[name].get(metric,0.)+value*n
            variances[name].append((final['generated_trial_variance_ratio'],n))
        with (out/'logs/progress.jsonl').open('a') as handle:
            handle.write(json.dumps({'batch':batch_no+1,'stimuli':stop,
                'seconds':time.perf_counter()-started})+'\n')
        print(json.dumps({'evaluation_stimuli':stop,'seconds':time.perf_counter()-started}),flush=True)
    all_predictions={name:{k:torch.cat(parts) for k,parts in views.items()}
                     for name,views in by_count.items()}
    rows=[]
    for name,views in all_predictions.items():
        for k,pred in views.items():
            row={'group':name,'draws':k,**score_mean(pred,truth_mean,ids,train_mean),
                 **image_specific_scores(pred,truth_mean,ids)}
            rows.append(row)
    for name,pred in (('Train_mean',train_mean[None].expand(len(ids),-1,-1)),
                      ('deterministic_mapper',torch.cat(deterministic))):
        rows.append({'group':name,'draws':1,**score_mean(pred,truth_mean,ids,train_mean),
                     **image_specific_scores(pred,truth_mean,ids)})
    sl_positions=np.linspace(0,len(ids)-1,min(20,len(ids))).round().astype(int)
    sl_predictions=(
            ('diffusion_correct',all_predictions['diffusion_correct'][args.draws]),
            ('diffusion_wrong',all_predictions['diffusion_wrong'][args.draws]),
            ('gaussian_residual',all_predictions['gaussian_residual'][args.draws]),
            ('deterministic_mapper',torch.cat(deterministic)))
    sl={name:float(score_sl_structure_mae(
             prediction[sl_positions],truth_mean[sl_positions]).mean())
        for name,prediction in sl_predictions}
    direct_sl={name:float(score_synchronization_likelihood(
             prediction[sl_positions],truth_mean[sl_positions]).mean())
        for name,prediction in sl_predictions}
    correct_rows,_=score_rows(all_predictions['diffusion_correct'][args.draws],truth_mean,
                              prediction_ids=ids,truth_ids=ids,unit='whitened_unitless')
    wrong_rows,_=score_rows(all_predictions['diffusion_wrong'][args.draws],truth_mean,
                            prediction_ids=ids,truth_ids=ids,unit='whitened_unitless')
    paired_advantage=(wrong_rows['mse']-correct_rows['mse']).double().numpy()
    rng=np.random.default_rng(args.noise_seed)
    bootstrap=rng.integers(0,len(ids),size=(2000,len(ids)))
    advantage_interval=np.quantile(paired_advantage[bootstrap].mean(1),[.025,.975]).tolist()
    with (out/'results.csv').open('w',newline='') as handle:
        fields=['group','draws','mse','pearson','cosine','r2','r2_vs_train_mean',
                'amplitude_ratio','psd_log10_mae_2_30','spatial_cov_cosine',
                'specific_pearson','specific_top1','candidate_images']
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for row in rows:writer.writerow({key:row.get(key) for key in fields})
    example=out/'example_first_stimulus.npz'
    np.savez_compressed(example,truth_mean=truth_mean[0].numpy(),
        subject=args.subject,
        first_generated=first_waveform,
        generated_mean=all_predictions['diffusion_correct'][args.draws][0].numpy(),
        wrong_mean=all_predictions['diffusion_wrong'][args.draws][0].numpy(),
        draws=args.draws,
        channel_names=np.asarray(train.channel_names),
        times_seconds=np.asarray(train.times),image_path=paths[0],
        unit='whitened_unitless')
    figure=plot_real_first_mean(truth_mean[0].numpy(),first_waveform,
        all_predictions['diffusion_correct'][args.draws][0].numpy(),
        train.channel_names,train.times,out/'figures/first_stimulus_63ch.png',
        title=f'Official test.pt: real 80-trial mean, one draw, {args.draws}-draw mean (whitened)')
    summary={'status':'exploratory_previously_viewed_official_test_80_draw_evaluation',
             'subject':args.subject,
             'protocol_sha256':protocol_sha,
             'model_seed':ck['seed'],'model_epoch':ck['epoch'],
             'stimuli':len(ids),'draws':args.draws,'sample_steps':args.sample_steps,
             'same_initial_noise_correct_wrong':True,
             'sample_scores':{name:{metric:value/len(ids) for metric,value in total.items()}
                              for name,total in sample_sums.items()},
             'generated_trial_variance_ratio':{name:sum(v*n for v,n in values)/len(ids)
                                                for name,values in variances.items()},
             'sl_upper_triangle_mae_20_stimuli':sl,
             'generated_vs_real_direct_sl_20_stimuli':direct_sl,
             'sl_subset_positions':sl_positions.tolist(),
             'wrong_minus_correct_MSE':float(paired_advantage.mean()),
             'wrong_minus_correct_MSE_CI95_stimulus_bootstrap':advantage_interval,
             'rows':rows,'figure':figure,
             'holdout_accessed':False,'test_pt_accessed':True,
             'test_previously_viewed':True,'test_not_sealed':True,
             'upstream_train_only_whitening':False,
             'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
             'seconds':time.perf_counter()-started}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'subject':args.subject,
        'protocol_path':str(args.protocol.resolve()) if args.protocol else None,
        'protocol_sha256':protocol_sha,
        'diffusion_checkpoint':str(args.diffusion_checkpoint.resolve()),
        'diffusion_sha256':checksum(args.diffusion_checkpoint),
        'mapper_checkpoint':str(args.mapper_checkpoint.resolve()),
        'mapper_sha256':checksum(args.mapper_checkpoint),
        'vae_checkpoint':str(args.vae_checkpoint.resolve()),
        'vae_sha256':checksum(args.vae_checkpoint),
        'vit_checkpoint':str(args.vit_checkpoint.resolve()),
        'vit_sha256':checksum(args.vit_checkpoint),
        'split':'official test.pt (previously viewed); E04 Train used only for Train-mean',
        'split_sha256':EXPECTED_SPLIT_SHA,
        'selection':'all 200 official test stimuli in stored order',
        'stimuli':200,'real_repeats':80,'draws':args.draws,'sample_steps':args.sample_steps,
        'batch':args.batch,'noise_seed':args.noise_seed,'clip_x0':3.,
        'SL':{'delay':2,'embedding':3,'theiler':5,'window':40,
              'p_ref':.1,'anchor_stride':4,'stimuli':len(sl_positions)}},indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'command':' '.join(sys.argv),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None},indent=2)+'\n')
    print(json.dumps({'status':summary['status'],'seed':ck['seed'],
        'correct_MSE_final':next(row['mse'] for row in rows if row['group']=='diffusion_correct' and row['draws']==args.draws),
        'wrong_MSE_final':next(row['mse'] for row in rows if row['group']=='diffusion_wrong' and row['draws']==args.draws),
        'seconds':summary['seconds']}),flush=True)


if __name__=='__main__':main()
