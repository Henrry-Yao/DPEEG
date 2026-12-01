"""M1.5 Val-only evaluation of one saved 1–80-draw running-mean output."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset,EXPECTED_SPLIT_SHA
from eeg_pipeline.m1_metrics import score_rows,image_specific_scores


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prediction',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    (out/'logs').mkdir(parents=True)
    (out/'figures').mkdir()
    with np.load(args.prediction,allow_pickle=False) as record:
        if str(record['unit'])!='whitened_unitless' or str(record['subject'])!='sub-08':
            raise ValueError('prediction representation mismatch')
        paths=list(map(str,record['image_paths']))
        channels=list(map(str,record['channel_names']))
        times=np.asarray(record['times_seconds'],dtype=np.float32)
        first=np.asarray(record['first_eeg'],dtype=np.float32)
        means=np.asarray(record['mean_at_counts'],dtype=np.float32)
        counts=list(map(int,record['counts']))
        draws=int(record['draws'])
    if counts[-1]!=draws or means.shape!=(len(counts),len(paths),63,250):
        raise ValueError('incomplete draw count curve')
    data=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt'
    manifest=ROOT/'expresult/E04/split_manifest.csv'
    train=DPEEGProcessedDataset(data,manifest,'Train')
    val=DPEEGProcessedDataset(data,manifest,'Val',loaded_data=train.loaded_data)
    lookup={str(val.images[i,0]):i for i in val.image_indices}
    if len(set(paths))!=len(paths) or any(p not in lookup for p in paths):
        raise ValueError('all images must be distinct E04 Val stimuli')
    if channels!=val.channel_names or not np.allclose(times,val.times,atol=1e-6):
        raise ValueError('channel or time metadata mismatch')
    ids=[lookup[p] for p in paths]
    truth=torch.as_tensor(val.eeg[ids],dtype=torch.float32).mean(1)
    train_total=torch.zeros(63,250,dtype=torch.float64)
    for start in range(0,len(train.image_indices),64):
        subset=train.image_indices[start:start+64]
        train_total+=torch.as_tensor(train.eeg[subset]).double().sum((0,1))
    train_mean=(train_total/(len(train.image_indices)*4)).float()
    rows=[]
    for name,pred,k in [('first_draw',first,1)]+[(f'mean_{count}',means[i],count)
                                               for i,count in enumerate(counts)]:
        metric,flags=score_rows(pred,truth,prediction_ids=ids,truth_ids=ids,
                                unit='whitened_unitless',train_mean=train_mean)
        item={'view':name,'draws':k,'stimuli':len(ids),
              **{key:float(values.double().mean()) for key,values in metric.items()},
              'anomalies':flags}
        if len(ids)>1:
            item.update(image_specific_scores(pred,truth,ids))
        rows.append(item)
    with (out/'results.csv').open('w',newline='') as handle:
        fields=['view','draws','stimuli','mse','pearson','cosine','r2','r2_vs_train_mean',
                'amplitude_ratio','psd_log10_mae_2_30','spatial_cov_cosine',
                'specific_pearson','specific_top1','candidate_images']
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for item in rows:
            writer.writerow({key:item.get(key) for key in fields})
    summary={'status':'exploratory_Val_running_mean_curve','rows':rows,
             'holdout_accessed':False,'test_pt_accessed':False,
             'signal_unit':'whitened_unitless'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'prediction':str(args.prediction.resolve()),
        'split':'E04 Val','split_sha256':EXPECTED_SPLIT_SHA,
        'truth':'four-trial stimulus mean','sampling_curve_counts':counts},indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'command':' '.join(sys.argv),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'torch':torch.__version__},indent=2)+'\n')
    (out/'logs/evaluate.jsonl').write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
    print(json.dumps({'stimuli':len(ids),'draws':draws,
                      'mean_mse':rows[-1]['mse'],'mean_pearson':rows[-1]['pearson']}))


if __name__=='__main__':main()
