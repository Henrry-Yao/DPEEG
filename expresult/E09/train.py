"""E09 exploratory diffusion on frozen E08 Z1; no Holdout is read."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, LABEL, EXPECTED_SPLIT_SHA
from models.v4_spatiotemporal import SpatiotemporalAE, ConditionalDenoiser, cosine_alpha_bars, sample_latent
HERE=Path(__file__).resolve().parent
DATA=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt'
SPLIT=ROOT/'expresult/E04/split_manifest.csv'
FEATURES=ROOT.parent/'data/things-eeg/Image_feature/FoveaBlur/eeg_intra-subject_ubp_EEGProjectLayer_RN50_train.pt'
AE_CKPT=ROOT/'expresult/E08/run_legacy_20261124/checkpoints/R2-Z1-convergence_best.pt'
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def log(record):
    line=json.dumps(record,ensure_ascii=False,allow_nan=False); print(line,flush=True)
    with (HERE/'logs/train.log').open('a',encoding='utf-8') as f:f.write(line+'\n')

def features(ds,cache):
    paths=[str(ds.images[i,0]) for i in ds.image_indices]
    if any(p not in cache for p in paths):raise ValueError('missing paired image feature')
    x=torch.stack([cache[p].float() for p in paths])
    assert x.shape==(len(paths),1024) and torch.isfinite(x).all()
    return x

@torch.no_grad()
def encode(ds,ae):
    out=[]
    for start in range(0,len(ds.image_indices),64):
        ids=ds.image_indices[start:start+64]
        eeg=torch.as_tensor(ds.eeg[ids],device=DEVICE).float().reshape(-1,63,250)
        z=ae.encoder(eeg)
        assert z.shape==(len(ids)*4,64,63) and torch.isfinite(z).all()
        out.append(z.cpu().half().reshape(len(ids),4,64,63))
    return torch.cat(out)

def loss(model,z,v,alpha,drop,generator=None):
    steps=len(alpha)
    t=torch.randint(steps,(len(z),),device=DEVICE,generator=generator)
    noise=torch.randn(z.shape,device=DEVICE,generator=generator)
    noisy=alpha[t,None,None].sqrt()*z+(1-alpha[t,None,None]).sqrt()*noise
    keep=(torch.rand(len(z),device=DEVICE,generator=generator)>=drop).float()
    pred=model(noisy,t.float()/(steps-1),v,torch.zeros(len(z),device=DEVICE,dtype=torch.long),keep)
    return F.mse_loss(pred,noise)

@torch.no_grad()
def validation(model,z,v,mu,sigma,alpha,group,seed):
    model.eval(); g=torch.Generator(device=DEVICE).manual_seed(seed); sums=0.;n=0
    for start in range(0,len(z),128):
        zz=(z[start:start+128].to(DEVICE).float()-mu)/sigma
        vv=v[start:start+128].to(DEVICE)
        if group=='G3_train_shuffle':vv=vv.roll(4,0)
        l=loss(model,zz,vv,alpha,1. if group=='G2_unconditional' else 0.,g)
        sums+=l.item()*len(zz);n+=len(zz)
    return sums/n

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=4);p.add_argument('--steps',type=int,default=32)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--seed',type=int,default=20261124);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();(HERE/'logs').mkdir(exist_ok=True);(HERE/'checkpoints').mkdir(exist_ok=True)
    torch.manual_seed(a.seed);np.random.seed(a.seed);start=time.perf_counter()
    tr=DPEEGProcessedDataset(DATA,SPLIT,'Train');va=DPEEGProcessedDataset(DATA,SPLIT,'Val',loaded_data=tr.loaded_data)
    assert set(tr.image_indices).isdisjoint(va.image_indices)
    cache=torch.load(FEATURES,map_location='cpu',weights_only=False)['img_features']['medium']
    vt=features(tr,cache);vv=features(va,cache)
    ck=torch.load(AE_CKPT,map_location='cpu',weights_only=False)
    assert (ck['representation'],ck['latent_dim'],ck['split_sha256'])==(LABEL,64,EXPECTED_SPLIT_SHA)
    ae=SpatiotemporalAE(63,latent_dim=64).to(DEVICE).eval();ae.load_state_dict(ck['state_dict'])
    for par in ae.parameters():par.requires_grad_(False)
    zt=encode(tr,ae);zv=encode(va,ae).reshape(-1,64,63)
    mu=zt.float().mean((0,1,3))[None,:,None].to(DEVICE)
    sigma=zt.float().std((0,1,3)).clamp_min(1e-4)[None,:,None].to(DEVICE)
    alpha=cosine_alpha_bars(a.steps,DEVICE)
    log({'event':'data_ready','train':list(zt.shape),'val':list(zv.shape),'unit':'whitened_unitless','strict_independence':False})
    rows=[]
    for group in ('G2_unconditional','G3_train_shuffle','G4_conditional'):
        torch.manual_seed(a.seed);model=ConditionalDenoiser(channels=64).to(DEVICE)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        best=float('inf');group_start=time.perf_counter()
        for epoch in range(1,(1 if a.smoke else a.epochs)+1):
            model.train();order=torch.randperm(len(zt)*4);total=0.;seen=0
            for start_id in range(0,len(order),a.batch):
                ids=order[start_id:start_id+a.batch]
                z=(zt[ids//4,ids%4].to(DEVICE).float()-mu)/sigma
                v=vt[ids//4].to(DEVICE)
                if group=='G3_train_shuffle':v=vt[((ids//4)+1)%len(vt)].to(DEVICE)
                opt.zero_grad(set_to_none=True)
                l=loss(model,z,v,alpha,1. if group=='G2_unconditional' else .1)
                if not torch.isfinite(l):raise ValueError('nonfinite loss')
                l.backward()
                if not any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('invalid gradients')
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                total+=l.item()*len(ids);seen+=len(ids)
                if a.smoke:break
            score=None if a.smoke else validation(model,zv,vv.repeat_interleave(4,0),mu,sigma,alpha,group,a.seed+1)
            log({'group':group,'epoch':epoch,'train_noise_mse':total/seen,'val_noise_mse':score,'seconds':time.perf_counter()-group_start})
            if score is not None and score<best:
                best=score
                torch.save({'state_dict':model.state_dict(),'mu':mu.cpu(),'sigma':sigma.cpu(),'group':group,
                  'epoch':epoch,'val_noise_mse':score,'steps':a.steps,'seed':a.seed,'representation':LABEL,
                  'split_sha256':EXPECTED_SPLIT_SHA,'ae_checkpoint':str(AE_CKPT)},HERE/'checkpoints'/f'{group}.pt')
        if a.smoke:
            with torch.no_grad():
                v=vv[:2].to(DEVICE);z=sample_latent(model,v,None,(2,64,63),steps=a.steps,
                    generator=torch.Generator(device=DEVICE).manual_seed(a.seed))
                eeg=ae.decoder(z*sigma+mu,250)
                assert eeg.shape==(2,63,250) and torch.isfinite(eeg).all()
            log({'group':group,'inference_shape':list(eeg.shape),'backward':True,'finite':True})
        rows.append({'group':group,'train_noise_mse':total/seen,'best_val_noise_mse':None if a.smoke else best,
          'parameters':sum(p.numel() for p in model.parameters()),'train_seconds':time.perf_counter()-group_start,
          'epochs':1 if a.smoke else a.epochs})
    dest=HERE/('smoke_results.csv' if a.smoke else 'train_results.csv')
    with dest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/'run_info.json').write_text(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,
      'gpu':torch.cuda.get_device_name() if DEVICE.type=='cuda' else None,'seed':a.seed,'steps':a.steps,
      'batch':a.batch,'epochs':a.epochs,'split_sha256':EXPECTED_SPLIT_SHA,'data':str(DATA),
      'features':str(FEATURES),'ae_checkpoint':str(AE_CKPT),'strict_independence':False,
      'seconds':time.perf_counter()-start},ensure_ascii=False,indent=2)+'\n')
    log({'event':'done','smoke':a.smoke,'seconds':time.perf_counter()-start})

if __name__=='__main__':main()
