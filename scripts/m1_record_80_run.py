"""Finalize a saved M1.5 one-image 80-draw run and its Val curve."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--vit-checkpoint',type=Path,required=True)
    ap.add_argument('--vae-checkpoint',type=Path,required=True)
    ap.add_argument('--mapper-checkpoint',type=Path,required=True)
    ap.add_argument('--diffusion-checkpoint',type=Path,required=True)
    args=ap.parse_args()
    out=args.run.resolve()
    if any((out/name).exists() for name in ('results.csv','summary.json','config.json','run_info.json')):
        raise FileExistsError('run record exists')
    source=out/'sample.npz'
    evaluation=json.loads((out/'evaluation/summary.json').read_text())
    with np.load(source,allow_pickle=False) as data:
        first=np.asarray(data['first_eeg'],dtype=np.float32)
        mean=np.asarray(data['mean_eeg'],dtype=np.float32)
        k=list(map(int,data['counts']))
        draws=int(data['draws'])
        seed=int(data['seed'])
        paths=list(map(str,data['image_paths']))
    if first.shape!=(1,63,250) or mean.shape!=first.shape or not np.isfinite(first).all() or not np.isfinite(mean).all():
        raise ValueError('invalid saved EEG')
    if draws!=80 or k!=[1,2,4,8,16,32,40,80] or evaluation['rows'][-1]['draws']!=80:
        raise ValueError('incomplete 80-draw protocol')
    figure=out/'figures/real_first_mean_63ch.png'
    if not figure.is_file():raise FileNotFoundError(figure)
    with (out/'evaluation/results.csv').open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    with (out/'results.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={'status':'trained_image_to_eeg_80_draw_single_Val_stimulus',
             'draws':draws,'seed':seed,'image_paths':paths,
             'first_mse':evaluation['rows'][0]['mse'],
             'mean80_mse':evaluation['rows'][-1]['mse'],
             'first_pearson':evaluation['rows'][0]['pearson'],
             'mean80_pearson':evaluation['rows'][-1]['pearson'],
             'target_EEG_used_for_generation':False,
             'target_EEG_used_for_evaluation_and_figure':True,
             'condition_advantage':'not_established_by_single_image',
             'holdout_accessed':False,'test_pt_accessed':False,
             'file_bytes':source.stat().st_size,
             'figure':str(figure)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'subject':'sub-08',
        'representation':'legacy_whitened_exploratory','split':'E04 Val',
        'image_paths':paths,'draws':draws,'seed':seed,'sample_steps':20,
        'clip_x0':3.,'checkpoints':{key:{'path':str(path.resolve()),'sha256':sha(path)}
            for key,path in (('vit',args.vit_checkpoint),('vae',args.vae_checkpoint),
                             ('mapper',args.mapper_checkpoint),('diffusion',args.diffusion_checkpoint))}},indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'record_command':' '.join(sys.argv),
        'generation_entry':'main.py --m1-mode generate',
        'evaluation_entry':'main.py --m1-mode evaluate',
        'visualization_entry':'main.py --m1-mode visualize',
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()},indent=2)+'\n')
    (out/'logs').mkdir(exist_ok=True)
    (out/'logs/run.jsonl').write_text(json.dumps(summary)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
