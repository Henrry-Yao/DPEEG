"""Visualize one saved 1–80-draw output against E04 Train/Val real EEG."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eeg_pipeline.dpeeg import DPEEGProcessedDataset
from eeg_pipeline.m1_visualize import plot_real_first_mean


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prediction',type=Path,required=True)
    ap.add_argument('--split',choices=('Train','Val'),required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    with np.load(args.prediction,allow_pickle=False) as data:
        subject=str(data['subject'])
        if str(data['unit'])!='whitened_unitless' or subject not in tuple(f'sub-{i:02d}' for i in range(1,11)):
            raise ValueError('prediction representation mismatch')
        paths=list(map(str,data['image_paths']))
        if len(paths)!=1:
            raise ValueError('one image required for 63-channel comparison')
        first=np.asarray(data['first_eeg'],dtype=np.float32)
        mean=np.asarray(data['mean_eeg'],dtype=np.float32)
        channels=list(map(str,data['channel_names']))
        times=np.asarray(data['times_seconds'],dtype=np.float32)
        draws=int(data['draws'])
    source=ROOT.parent/'data/things-eeg/Preprocessed_data_250Hz_whiten'/subject/'train.pt'
    manifest=ROOT/'expresult/E04/split_manifest.csv'
    ds=DPEEGProcessedDataset(source,manifest,args.split)
    mapping={str(ds.images[i,0]):i for i in ds.image_indices}
    if paths[0] not in mapping or channels!=ds.channel_names or not np.allclose(times,ds.times,atol=1e-6):
        raise ValueError('image, channel order, or time axis mismatch')
    truth=np.asarray(ds.eeg[mapping[paths[0]]],dtype=np.float32).mean(0)
    result=plot_real_first_mean(truth,first[0],mean[0],channels,times,args.output,
             title=f'{args.split} stimulus: real four-trial mean, one draw, {draws}-draw mean (whitened)')
    print(json.dumps({**result,'draws':draws,'split':args.split,
                      'generation_read_target_EEG':False,
                      'visualization_read_target_EEG':True}))


if __name__=='__main__':main()
