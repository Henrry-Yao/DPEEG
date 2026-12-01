"""M1.1 fixed EEG evaluation; all scores are per sample before stimulus averaging.

The representation and sample IDs are mandatory. Zero variance/norm scores are
set to 0 and counted; NaN/Inf inputs are rejected. No silent rescaling occurs.
"""
import torch
from torch.nn import functional as F
import numpy as np

FIELDS=('mse','pearson','cosine','r2','r2_vs_train_mean','channel_pearson',
        'psd_log10_mae_2_30','spatial_cov_cosine')

def fixed_image_mismatch(stimulus_ids,seed=20261127):
    """Fixed derangement of unique image conditions, independent of EEG values."""
    ids=list(stimulus_ids)
    if len(ids)<2 or len(set(ids))!=len(ids):raise ValueError('at least two unique images required')
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(ids))
    # Rotating permutation entries resolves every fixed point without retries.
    fixed=np.flatnonzero(order==np.arange(len(ids)))
    if len(fixed)==1:
        i=int(fixed[0]);j=(i+1)%len(ids);order[i],order[j]=order[j],order[i]
    elif len(fixed)>1:
        order[fixed]=np.roll(order[fixed],1)
    if np.any(order==np.arange(len(ids))):raise RuntimeError('derangement failed')
    return order

def _tensor(x):
    x=torch.as_tensor(x,dtype=torch.float32)
    if x.ndim!=3 or not torch.isfinite(x).all():raise ValueError('finite [N,C,T] EEG required')
    return x

@torch.no_grad()
def score_rows(pred,truth,*,prediction_ids,truth_ids,unit,channels=63,length=250,
               sfreq=250.,train_mean=None,eps=1e-8,prediction_unit=None,truth_unit=None):
    p=_tensor(pred);y=_tensor(truth)
    if p.shape!=y.shape or p.shape[1:]!=(channels,length):raise ValueError('EEG shape mismatch')
    if unit!='whitened_unitless':raise ValueError('unsupported or mismatched EEG unit')
    if prediction_unit not in (None,unit) or truth_unit not in (None,unit):
        raise ValueError('prediction and truth unit mismatch')
    if list(prediction_ids)!=list(truth_ids) or len(prediction_ids)!=len(p):raise ValueError('stimulus pairing mismatch')
    if sfreq<=0 or length<2:raise ValueError('invalid sampling metadata')
    n=len(p);pf=p.flatten(1);yf=y.flatten(1)
    mse=(pf-yf).square().mean(1)
    pred_rms=pf.square().mean(1).sqrt();truth_rms=yf.square().mean(1).sqrt()
    amp_ratio=pred_rms/truth_rms.clamp_min(eps)
    pc=pf-pf.mean(1,keepdim=True);yc=yf-yf.mean(1,keepdim=True)
    pd=pc.square().sum(1);yd=yc.square().sum(1)
    zero_pearson=(pd<=eps)|(yd<=eps)
    pear=torch.where(zero_pearson,torch.zeros_like(pd),(pc*yc).sum(1)/(pd*yd).sqrt().clamp_min(eps))
    pn=pf.square().sum(1);yn=yf.square().sum(1)
    zero_cosine=(pn<=eps)|(yn<=eps)
    cosine=torch.where(zero_cosine,torch.zeros_like(pn),(pf*yf).sum(1)/(pn*yn).sqrt().clamp_min(eps))
    r2=torch.where(yd<=eps,torch.zeros_like(yd),1-(pf-yf).square().sum(1)/yd.clamp_min(eps))
    cp=p-p.mean(-1,keepdim=True);cy=y-y.mean(-1,keepdim=True)
    cd=cp.square().sum(-1)*cy.square().sum(-1)
    zero_channel=cd<=eps
    channel=torch.where(zero_channel,torch.zeros_like(cd),(cp*cy).sum(-1)/cd.sqrt().clamp_min(eps))
    freqs=torch.fft.rfftfreq(length,d=1/sfreq).to(p.device)
    keep=(freqs>=2)&(freqs<=30)
    if not bool(keep.any()):raise ValueError('PSD band empty')
    win=torch.hann_window(length,device=p.device)
    pp=torch.fft.rfft(p*win,dim=-1).abs().square()
    yp=torch.fft.rfft(y*win,dim=-1).abs().square()
    psd=(torch.log10(pp[...,keep]+eps)-torch.log10(yp[...,keep]+eps)).abs().mean((1,2))
    covp=(cp@cp.transpose(-1,-2))/(length-1)
    covy=(cy@cy.transpose(-1,-2))/(length-1)
    cov=F.cosine_similarity(covp.flatten(1),covy.flatten(1),dim=1,eps=eps)
    row={'mse':mse,'pearson':pear,'cosine':cosine,'r2':r2,
         'prediction_rms':pred_rms,'truth_rms':truth_rms,'amplitude_ratio':amp_ratio,
         'channel_pearson':channel.mean(1),'psd_log10_mae_2_30':psd,'spatial_cov_cosine':cov}
    if train_mean is not None:
        base=_tensor(torch.as_tensor(train_mean).reshape(1,channels,length)).to(p.device)
        baseline=(base-y).square().mean((1,2))
        row['r2_vs_train_mean']=torch.where(baseline<=eps,torch.zeros_like(baseline),1-mse/baseline.clamp_min(eps))
    anomalies={'zero_flat_variance':int(zero_pearson.sum()),'zero_flat_norm':int(zero_cosine.sum()),
      'zero_channel_variance':int(zero_channel.sum()),'zero_truth_variance_r2':int((yd<=eps).sum()),
      'amplitude_ratio_outside_0.1_to_10':int(((amp_ratio<.1)|(amp_ratio>10)).sum()),
      'zero_baseline_error':int((baseline<=eps).sum()) if train_mean is not None else 0}
    return row,anomalies

def summarize(rows,anomalies):
    return {**{k:float(v.double().mean()) for k,v in rows.items()},
            'n':len(rows['mse']),'anomalies':anomalies}

@torch.no_grad()
def evaluate_views(pred,truth,stimulus_ids,*,unit,train_mean=None,sfreq=250.):
    """Reconstruction: [stimuli,repeats,C,T] paired by trial order."""
    p=torch.as_tensor(pred);y=torch.as_tensor(truth)
    if p.shape!=y.shape or p.ndim!=4:raise ValueError('paired trial arrays required')
    n,r,c,t=p.shape
    if len(stimulus_ids)!=n or len(set(stimulus_ids))!=n:raise ValueError('unique stimulus IDs required')
    ids=[item for item in stimulus_ids for _ in range(r)]
    single,a=score_rows(p.reshape(-1,c,t),y.reshape(-1,c,t),prediction_ids=ids,
      truth_ids=ids,unit=unit,channels=c,length=t,sfreq=sfreq,train_mean=train_mean)
    mean,b=score_rows(p.float().mean(1),y.float().mean(1),prediction_ids=stimulus_ids,
      truth_ids=stimulus_ids,unit=unit,channels=c,length=t,sfreq=sfreq,train_mean=train_mean)
    return {'single_trial':summarize(single,a),'stimulus_mean':summarize(mean,b)}

@torch.no_grad()
def evaluate_generation(draws,truth,stimulus_ids,*,unit,train_mean=None,sfreq=250.):
    """Generated [stimuli,draws,C,T] vs true [stimuli,repeats,C,T]."""
    p=torch.as_tensor(draws);y=torch.as_tensor(truth)
    if p.ndim!=4 or y.ndim!=4 or p.shape[0]!=y.shape[0] or p.shape[2:]!=y.shape[2:]:
        raise ValueError('generated and true trial dimensions mismatch')
    n,d,c,t=p.shape
    if len(stimulus_ids)!=n or len(set(stimulus_ids))!=n:raise ValueError('unique stimulus IDs required')
    ids=[item for item in stimulus_ids for _ in range(d)]
    target=y.float().mean(1)
    sample,a=score_rows(p.reshape(-1,c,t),target.repeat_interleave(d,0),prediction_ids=ids,
      truth_ids=ids,unit=unit,channels=c,length=t,sfreq=sfreq,train_mean=train_mean)
    mean,b=score_rows(p.float().mean(1),target,prediction_ids=stimulus_ids,
      truth_ids=stimulus_ids,unit=unit,channels=c,length=t,sfreq=sfreq,train_mean=train_mean)
    return {'generated_sample_vs_true_mean':summarize(sample,a),
            'generated_mean_vs_true_mean':summarize(mean,b),
            'draws_per_stimulus':d,'true_repeats_per_stimulus':y.shape[1]}


@torch.no_grad()
def image_specific_scores(pred,truth,stimulus_ids,*,eps=1e-8):
    """Stimulus-centered flat correlation and image retrieval, as in the 40/40 diagnostic.

    Input is one waveform per distinct stimulus. Both sides have their own
    across-stimulus common response removed. No trial is a separate candidate.
    """
    p=_tensor(pred);y=_tensor(truth)
    if p.shape!=y.shape or len(p)<2 or len(stimulus_ids)!=len(p) or len(set(stimulus_ids))!=len(p):
        raise ValueError('matched distinct stimuli and [N,C,T] EEG required')
    p=(p-p.mean(0)).flatten(1);y=(y-y.mean(0)).flatten(1)
    p=p-p.mean(1,keepdim=True);y=y-y.mean(1,keepdim=True)
    pn=p.square().sum(1).sqrt();yn=y.square().sum(1).sqrt()
    p=p/pn.clamp_min(eps)[:,None];y=y/yn.clamp_min(eps)[:,None]
    similarity=p@y.T
    return {'specific_pearson':float(similarity.diag().double().mean()),
            'specific_top1':float((similarity.argmax(1)==torch.arange(len(p))).float().mean()),
            'candidate_images':len(p),
            'zero_specific_pred_norm':int((pn<=eps).sum()),
            'zero_specific_truth_norm':int((yn<=eps).sum())}


class StreamingGenerationEvaluator:
    """Accumulate N images x up to 80 draws without storing all generated EEG.

    Call once per image batch and feed draw chunks [N,K,C,T]. The object keeps
    sum and sum of squares only. Truth repeats are supplied for this image batch.
    """
    def __init__(self,truth,stimulus_ids,*,expected_draws=80,unit,
                 train_mean=None,sfreq=250.):
        y=torch.as_tensor(truth,dtype=torch.float32)
        if y.ndim!=4 or y.shape[2:]!=(63,250) or not torch.isfinite(y).all():
            raise ValueError('finite [N,R,63,250] true repeats required')
        if len(stimulus_ids)!=len(y) or len(set(stimulus_ids))!=len(y):
            raise ValueError('unique stimulus IDs required')
        if expected_draws<1 or unit!='whitened_unitless':
            raise ValueError('invalid draw count or signal unit')
        self.truth_mean=y.mean(1)
        self.true_repeats=y.shape[1]
        self.truth_trial_variance=y.var(1,unbiased=False).double().mean((1,2))
        self.ids=list(stimulus_ids)
        self.expected_draws=expected_draws
        self.unit=unit
        self.train_mean=train_mean
        self.sfreq=sfreq
        self.count=0
        self.total=torch.zeros_like(self.truth_mean,dtype=torch.float64)
        self.total_squares=torch.zeros_like(self.total)
        self.score_totals={}
        self.anomalies={}

    @torch.no_grad()
    def update(self,draws):
        p=torch.as_tensor(draws,dtype=torch.float32)
        n=len(self.ids)
        if p.ndim!=4 or p.shape[0]!=n or p.shape[2:]!=(63,250) or not torch.isfinite(p).all():
            raise ValueError('finite [N,K,63,250] generated EEG required')
        k=p.shape[1]
        if k<1 or self.count+k>self.expected_draws:
            raise ValueError('draw count exceeds configured evaluation')
        self.total+=p.double().sum(1)
        self.total_squares+=p.double().square().sum(1)
        ids=[item for item in self.ids for _ in range(k)]
        rows,counts=score_rows(p.reshape(n*k,63,250),
                               self.truth_mean.repeat_interleave(k,0),
                               prediction_ids=ids,truth_ids=ids,unit=self.unit,
                               train_mean=self.train_mean,sfreq=self.sfreq)
        for key,value in rows.items():
            self.score_totals[key]=self.score_totals.get(key,0.)+float(value.double().sum())
        for key,value in counts.items():
            self.anomalies[key]=self.anomalies.get(key,0)+value
        self.count+=k

    @torch.no_grad()
    def finalize(self):
        if self.count!=self.expected_draws:
            raise ValueError('incomplete generated draws')
        mean=(self.total/self.count).float()
        ids=self.ids
        rows,counts=score_rows(mean,self.truth_mean,prediction_ids=ids,
                               truth_ids=ids,unit=self.unit,
                               train_mean=self.train_mean,sfreq=self.sfreq)
        variance=(self.total_squares/self.count-(self.total/self.count).square()).clamp_min(0).mean((1,2))
        ratio=variance/self.truth_trial_variance.clamp_min(1e-8)
        return {'generated_sample_vs_true_mean':{
                    **{key:value/(len(ids)*self.count) for key,value in self.score_totals.items()},
                    'n':len(ids)*self.count,'anomalies':self.anomalies},
                'generated_mean_vs_true_mean':summarize(rows,counts),
                'generated_trial_variance_ratio':float(ratio.mean()),
                'image_specific_generated_mean':image_specific_scores(mean,self.truth_mean,ids),
                'draws_per_stimulus':self.count,
                'true_repeats_per_stimulus':self.true_repeats}


def _sl_recurrences(signal,*,delay=2,embedding=3,theiler=5,window=40,
                    p_ref=.1,anchor_stride=4):
    """Adaptive per-channel recurrences at shared time pairs."""
    x=np.asarray(signal,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=250 or x.shape[0]<2 or not np.isfinite(x).all():
        raise ValueError('finite [C,250] EEG required for SL')
    if not (1<=delay and 2<=embedding and 1<=theiler<window and
            0<p_ref<1 and 1<=anchor_stride):
        raise ValueError('invalid synchronization likelihood parameters')
    length=x.shape[1]-(embedding-1)*delay
    if window>=length:
        raise ValueError('SL temporal window exceeds embedded segment')
    vectors=np.stack([x[:,offset*delay:offset*delay+length]
                      for offset in range(embedding)],axis=-1)
    occurrences=[]
    for anchor in range(0,length,anchor_stride):
        neighbors=np.arange(max(0,anchor-window+1),min(length,anchor+window))
        neighbors=neighbors[np.abs(neighbors-anchor)>theiler]
        if len(neighbors)<2:
            continue
        distances=np.square(vectors[:,neighbors]-vectors[:,anchor,None]).sum(-1)
        selected=max(1,min(len(neighbors)-1,int(round(p_ref*len(neighbors)))))
        nearest=np.argpartition(distances,selected-1,axis=1)[:,:selected]
        recurrence=np.zeros_like(distances,dtype=np.uint8)
        np.put_along_axis(recurrence,nearest,1,axis=1)
        occurrences.append(recurrence)
    if not occurrences:
        raise ValueError('SL has no valid temporal pairs')
    return np.concatenate(occurrences,axis=1).astype(np.float32)


def synchronization_likelihood_matrix(signal,*,delay=2,embedding=3,
                                      theiler=5,window=40,p_ref=.1,
                                      anchor_stride=4):
    """Pairwise within-signal SL matrix; sparse short-window approximation."""
    rec=_sl_recurrences(signal,delay=delay,embedding=embedding,theiler=theiler,
                        window=window,p_ref=p_ref,anchor_stride=anchor_stride)
    counts=rec@rec.T
    baseline=rec.sum(1)
    # The denominator uses actual marginal recurrence, respecting integer
    # rounding of p_ref within each short anchor window.
    matrix=counts/np.maximum(np.sqrt(np.outer(baseline,baseline)),1e-8)
    matrix=np.clip((matrix+matrix.T)/2,0,1)
    np.fill_diagonal(matrix,1.)
    return matrix


def score_synchronization_likelihood(pred,truth,*,unit='whitened_unitless',
                                     **sl_parameters):
    """Generated-vs-real per-channel SL, then channel mean; higher is better.

    This is closer to Xu et al.'s two-time-series definition than a comparison
    of within-signal connectivity matrices, but exact paper hyperparameters and
    aggregation are unavailable, so its numerical values are not paper-aligned.
    """
    p=np.asarray(pred,dtype=np.float32);y=np.asarray(truth,dtype=np.float32)
    if p.shape!=y.shape or p.ndim!=3 or p.shape[1:]!=(63,250):
        raise ValueError('matched [N,63,250] EEG required')
    if unit!='whitened_unitless':
        raise ValueError('unsupported SL signal representation')
    scores=[]
    for generated,real in zip(p,y):
        a=_sl_recurrences(generated,**sl_parameters)
        b=_sl_recurrences(real,**sl_parameters)
        joint=(a*b).sum(1)
        marginals=np.sqrt(a.sum(1)*b.sum(1))
        channel_scores=np.clip(joint/np.maximum(marginals,1e-8),0,1)
        valid=(generated.var(1)>1e-8)&(real.var(1)>1e-8)
        scores.append(float(np.where(valid,channel_scores,0).mean()))
    return np.asarray(scores,dtype=np.float64)


def score_sl_structure_mae(pred,truth,*,unit='whitened_unitless',**sl_parameters):
    """Within-signal 63x63 SL-matrix upper-triangle error; lower is better."""
    p=np.asarray(pred,dtype=np.float32);y=np.asarray(truth,dtype=np.float32)
    if p.shape!=y.shape or p.ndim!=3 or p.shape[1:]!=(63,250) or unit!='whitened_unitless':
        raise ValueError('matched whitened [N,63,250] EEG required')
    pairs=np.triu_indices(63,k=1)
    errors=[]
    for generated,real in zip(p,y):
        a=synchronization_likelihood_matrix(generated,**sl_parameters)
        b=synchronization_likelihood_matrix(real,**sl_parameters)
        errors.append(float(np.abs(a[pairs]-b[pairs]).mean()))
    return np.asarray(errors,dtype=np.float64)
