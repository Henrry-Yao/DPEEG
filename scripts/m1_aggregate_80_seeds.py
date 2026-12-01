"""Aggregate three M1.4 Val-only 80-draw runs and draw the K curve."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,action='append',required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if len(args.run)<3:raise ValueError('at least three trained seeds required')
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    (out/'logs').mkdir(parents=True)
    (out/'figures').mkdir()
    configs=[json.loads((p/'config.json').read_text()) for p in args.run]
    summaries=[json.loads((p/'summary.json').read_text()) for p in args.run]
    protocol=('split_sha256','stimuli','draws','sample_steps','noise_seed','clip_x0')
    if any(any(c[key]!=configs[0][key] for key in protocol) for c in configs[1:]):
        raise ValueError('evaluation protocols differ')
    seeds=[s['model_seed'] for s in summaries]
    if len(set(seeds))!=len(seeds):raise ValueError('duplicate model seeds')
    reference={(row['group'],row['draws']) for row in summaries[0]['rows']}
    if any({(row['group'],row['draws']) for row in s['rows']}!=reference for s in summaries[1:]):
        raise ValueError('metric groups or draw counts differ')
    keys=('mse','pearson','cosine','r2','amplitude_ratio','psd_log10_mae_2_30',
          'spatial_cov_cosine','specific_pearson','specific_top1')
    rows=[]
    for group,draws in sorted(reference,key=lambda x:(x[0],x[1])):
        source=[next(row for row in s['rows'] if row['group']==group and row['draws']==draws)
                for s in summaries]
        row={'group':group,'draws':draws,'model_seeds':len(seeds)}
        for key in keys:
            values=np.asarray([item[key] for item in source],dtype=np.float64)
            row[key+'_mean']=float(values.mean())
            row[key+'_sd']=float(values.std(ddof=1))
        rows.append(row)
    with (out/'results.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    colors={'diffusion_correct':'#1f77b4','diffusion_wrong':'#d62728',
            'gaussian_residual':'#2ca02c'}
    for group,color in colors.items():
        selected=[row for row in rows if row['group']==group]
        x=np.asarray([row['draws'] for row in selected])
        for axis,metric in zip(axes,('mse','pearson')):
            mean=np.asarray([row[metric+'_mean'] for row in selected])
            sd=np.asarray([row[metric+'_sd'] for row in selected])
            axis.plot(x,mean,marker='o',ms=3,label=group,color=color)
            axis.fill_between(x,mean-sd,mean+sd,alpha=.12,color=color)
    for group,color in (('Train_mean','#555555'),('deterministic_mapper','#9467bd')):
        row=next(item for item in rows if item['group']==group)
        for axis,metric in zip(axes,('mse','pearson')):
            axis.axhline(row[metric+'_mean'],ls='--',lw=1.2,label=group,color=color)
    for axis,label in zip(axes,('MSE ↓','Pearson ↑')):
        axis.set_xscale('log',base=2)
        axis.set_xticks([1,2,4,8,16,32,40,80])
        axis.set_xticklabels(['1','2','4','8','16','32','40','80'])
        axis.set_xlabel('Draws per image')
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='best')
    fig.suptitle('E04 Val: 200 stimuli, three model seeds, whitened EEG')
    fig.tight_layout()
    figure=out/'figures/generation_count_curve.png'
    fig.savefig(figure,dpi=170)
    plt.close(fig)
    advantages=[s['wrong_minus_correct_MSE'] for s in summaries]
    group80={row['group']:row for row in rows if row['draws']==80}
    summary={'status':'three_seed_exploratory_Val_aggregate',
             'model_seeds':seeds,'stimuli':configs[0]['stimuli'],
             'draws':configs[0]['draws'],
             'wrong_minus_correct_MSE_by_seed':advantages,
             'wrong_minus_correct_MSE_mean':float(np.mean(advantages)),
             'wrong_minus_correct_MSE_sd':float(np.std(advantages,ddof=1)),
             'MSE_80_by_group':{group:row['mse_mean'] for group,row in group80.items()},
             'Pearson_80_by_group':{group:row['pearson_mean'] for group,row in group80.items()},
             'figure':str(figure),
             'holdout_accessed':False,'test_pt_accessed':False,
             'strict_independence':False}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'config.json').write_text(json.dumps({'source_runs':[str(p.resolve()) for p in args.run],
        'protocol':{key:configs[0][key] for key in protocol},
        'aggregation':'mean and sample SD across model seeds; independent stimulus bootstrap in each source'},indent=2)+'\n')
    (out/'run_info.json').write_text(json.dumps({'command':' '.join(sys.argv),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],
                cwd=Path(__file__).resolve().parents[1],text=True).strip()},indent=2)+'\n')
    (out/'logs/run.jsonl').write_text(json.dumps(summary)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
