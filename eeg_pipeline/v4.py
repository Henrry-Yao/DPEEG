"""Lazy raw-BDF EEG reader and Train-only transforms. Requires verified pairing."""
import csv,json,hashlib
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly, iirnotch, filtfilt
from sklearn.covariance import LedoitWolf

FIELDS={'subject_id','session_id','run_id','trial_id','image_id','image_path','event_sample','event_time','split','mapping_status','raw_bdf_path','raw_bdf_sha256_expected'}
def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

class RawBidsEEGDataset:
    def __init__(self,manifest,raw_root,channel_names,split_manifest,split_sha256,target_sfreq=250,tmin=-0.2,tmax=1.0,statistics=None,notch_hz=None):
        with open(manifest,newline='') as f:self.rows=list(csv.DictReader(f))
        if not self.rows or any(not FIELDS.issubset(r) for r in self.rows):raise ValueError('manifest missing required fields')
        if any(r['mapping_status']!='verified_bdf_event' for r in self.rows):raise ValueError('raw event pairing unverified')
        if _sha(split_manifest)!=split_sha256:raise ValueError('E04 split hash mismatch')
        with open(split_manifest,newline='') as f:split_rows=list(csv.DictReader(f))
        by_id={str(int(r['image_index'])+1):r for r in split_rows}
        for r in self.rows:
            z=by_id.get(r['image_id'])
            if z is None or (r['image_path'],r['split'])!=(z['stimulus_image_path'],z['split']):raise ValueError('event-to-split mapping mismatch')
        ids=[r['trial_id'] for r in self.rows]
        if len(ids)!=len(set(ids)):raise ValueError('duplicate trial_id')
        self.raw_root=Path(raw_root).resolve();self.channel_names=tuple(channel_names)
        if not self.channel_names or len(set(self.channel_names))!=len(self.channel_names):raise ValueError('invalid channel list')
        if target_sfreq<=0 or not tmin<0<tmax:raise ValueError('invalid epoch')
        if notch_hz is not None and not 0<notch_hz<target_sfreq/2:raise ValueError('invalid notch frequency')
        self.split_sha256=split_sha256;self.sf=target_sfreq;self.tmin=tmin;self.tmax=tmax
        self.statistics=statistics;self.notch_hz=notch_hz;self._path=None;self._raw=None;self._verified_hashes={}
    def __len__(self):return len(self.rows)
    def _open(self,row):
        import mne
        p=(self.raw_root/row['raw_bdf_path']).resolve()
        if p!=self.raw_root and self.raw_root not in p.parents:raise ValueError('raw path escapes root')
        if not p.is_file():raise FileNotFoundError(p)
        expected=row['raw_bdf_sha256_expected']
        if len(expected)!=64:raise ValueError('BDF SHA256 required')
        if p not in self._verified_hashes:self._verified_hashes[p]=_sha(p)
        if self._verified_hashes[p]!=expected:raise ValueError('BDF SHA256 mismatch')
        if p!=self._path:self._raw=mne.io.read_raw_bdf(str(p),preload=False,verbose='ERROR');self._path=p
        return self._raw
    def physical(self,i):
        row=self.rows[i];raw=self._open(row);sf=float(raw.info['sfreq']);event=int(row['event_sample'])
        if raw.first_samp!=0 or abs(event/sf-float(row['event_time']))>2/sf:raise ValueError('event alignment unverified')
        if any(c not in raw.ch_names for c in self.channel_names):raise ValueError('missing EEG channel')
        start=event+round(self.tmin*sf);stop=event+round(self.tmax*sf)
        if start<0 or stop>raw.n_times:raise ValueError('epoch outside BDF')
        picks=[raw.ch_names.index(c) for c in self.channel_names]
        eeg=raw.get_data(picks=picks,start=start,stop=stop)*1e6  # MNE volts to µV
        ratio=Fraction(self.sf/sf).limit_denominator(10000)
        eeg=resample_poly(eeg,ratio.numerator,ratio.denominator,axis=-1)
        if self.notch_hz is not None:
            b,a=iirnotch(self.notch_hz,30,self.sf)
            eeg=filtfilt(b,a,eeg,axis=-1)
        times=self.tmin+np.arange(eeg.shape[1])/self.sf
        if not np.any(times<0):raise ValueError('no baseline samples')
        eeg-=eeg[:,times<0].mean(axis=1,keepdims=True)
        if not np.isfinite(eeg).all():raise ValueError('nonfinite EEG')
        return eeg,times,sf
    def get(self,i,representation='physical',poststim_only=False):
        row=self.rows[i];eeg,times,source_sfreq=self.physical(i)
        if representation!='physical':
            p=self.statistics
            if p is None or p['split_sha256']!=self.split_sha256 or tuple(p['channel_names'])!=self.channel_names:raise ValueError('matching Train statistics required')
            if row['session_id'] not in p['sessions']:raise ValueError('missing session statistics')
            z=p['sessions'][row['session_id']]
            if representation=='standardized':eeg=(eeg-z['mean'][:,None])/z['std'][:,None]
            elif representation=='mvnn':eeg=z['whitener']@eeg
            else:raise ValueError('unknown representation')
        if poststim_only:
            keep=(times>=0)&(times<1);eeg=eeg[:,keep];times=times[keep]
        return {'image_id':int(row['image_id']),'image_path':row['image_path'],'subject_id':row['subject_id'],'session_id':row['session_id'],'run_id':row['run_id'],'trial_id':row['trial_id'],'eeg':eeg,'channel_names':list(self.channel_names),'times':times,'sfreq':self.sf,'source_sfreq':source_sfreq,'signal_unit':'uV' if representation=='physical' else 'unitless','split':row['split'],'preprocess_version':'v4-e06-draft-1','representation':representation}

def fit_train_statistics(dataset,min_trials=64,eigen_floor_ratio=1e-6):
    """Read Train only; epoch LedoitWolf covariance, balanced by image then session."""
    if min_trials<2 or eigen_floor_ratio<=0:raise ValueError('invalid fit configuration')
    output={}
    for session in sorted({r['session_id'] for r in dataset.rows}):
        indices=[i for i,r in enumerate(dataset.rows) if r['session_id']==session and r['split']=='Train']
        if len(indices)<min_trials:raise ValueError('insufficient Train trials in '+session)
        sums=squares=None;total=0;groups={}
        for i in indices:
            x,_,_=dataset.physical(i)
            if sums is None:sums=np.zeros(x.shape[0]);squares=np.zeros(x.shape[0])
            sums+=x.sum(axis=1);squares+=(x*x).sum(axis=1);total+=x.shape[1]
            image=dataset.rows[i]['image_id'];cov=LedoitWolf().fit(x.T).covariance_
            if image not in groups:groups[image]=[np.zeros_like(cov),0]
            groups[image][0]+=cov;groups[image][1]+=1
        mean=sums/total;std=np.sqrt(np.maximum(squares/total-mean**2,0))
        if np.any(std<=0):raise ValueError('constant EEG channel')
        sigma=np.mean([a/n for a,n in groups.values()],axis=0);sigma=(sigma+sigma.T)/2
        eig,vec=np.linalg.eigh(sigma)
        if not np.isfinite(eig).all() or eig[-1]<=0:raise ValueError('invalid covariance')
        floor=max(eig[-1]*eigen_floor_ratio,np.finfo(float).eps);stable=np.maximum(eig,floor)
        output[session]={'mean':mean,'std':std,'whitener':(vec*stable**-0.5)@vec.T,'train_trials':len(indices),'train_conditions':len(groups),'min_eigenvalue':float(eig[0]),'max_eigenvalue':float(eig[-1]),'eigen_floor':float(floor),'condition_number':float(stable[-1]/stable[0])}
    return {'split_sha256':dataset.split_sha256,'channel_names':dataset.channel_names,'preprocess_version':'v4-e06-draft-1','sessions':output}

def save_statistics(path,stats):
    meta={k:v for k,v in stats.items() if k!='sessions'}
    meta['sessions']={s:{k:v for k,v in z.items() if not isinstance(v,np.ndarray)} for s,z in stats['sessions'].items()}
    arrays={'metadata':np.array(json.dumps(meta))}
    for s,z in stats['sessions'].items():
        for k in ('mean','std','whitener'):arrays[s+'__'+k]=z[k]
    np.savez_compressed(path,**arrays)

def load_statistics(path):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']))
        for s,z in meta['sessions'].items():
            for k in ('mean','std','whitener'):z[k]=data[s+'__'+k].copy()
    return meta
