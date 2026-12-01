"""Requested read-only diagnostic on historical whitened sub-08 test.pt.

This reads the historical test set, so its output is not sealed Holdout evidence.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def flat_r(pred, truth):
    pred, truth = pred.flatten(1), truth.flatten(1)
    pred = pred - pred.mean(1, keepdim=True)
    truth = truth - truth.mean(1, keepdim=True)
    return ((pred * truth).sum(1) / (pred.norm(dim=1) * truth.norm(dim=1))).mean().item()


def specific(pred, truth):
    pred = (pred - pred.mean(0)).flatten(1)
    truth = (truth - truth.mean(0)).flatten(1)
    pred = (pred - pred.mean(1, keepdim=True)) / pred.std(1, keepdim=True)
    truth = (truth - truth.mean(1, keepdim=True)) / truth.std(1, keepdim=True)
    correlation = pred @ truth.T / pred.shape[1]
    return (correlation.diag().mean().item(),
            (correlation.argmax(1) == torch.arange(len(correlation))).float().mean().item())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08"
    train = torch.load(root / "train.pt", map_location="cpu", weights_only=False)
    test = torch.load(root / "test.pt", map_location="cpu", weights_only=False)
    xtrain = torch.as_tensor(np.asarray(train["eeg"]), dtype=torch.float32)
    xtest = torch.as_tensor(np.asarray(test["eeg"]), dtype=torch.float32)
    print("shapes:", tuple(xtrain.shape), tuple(xtest.shape), flush=True)
    if xtrain.shape != (16540, 4, 63, 250) or xtest.shape != (200, 80, 63, 250):
        raise ValueError("unexpected EEG shape; inspect time axis before computing")
    if not torch.isfinite(xtrain).all() or not torch.isfinite(xtest).all():
        raise ValueError("nonfinite EEG")
    grand = xtrain.mean((0, 1))
    y80 = xtest.mean(1)
    train_mean_test=flat_r(grand.expand_as(y80), y80)
    print("测试集 Train-mean Pearson:", train_mean_test, flush=True)
    generator = torch.Generator().manual_seed(0)
    perm = torch.randperm(80, generator=generator)
    first = xtest[:, perm[:40]].mean(1)
    second = xtest[:, perm[40:]].mean(1)
    half=flat_r(second, first)
    half_train_mean=flat_r(grand.expand_as(first), first)
    unique_r,top1=specific(second, first)
    print("40对40 半分天花板 Pearson:", half, flush=True)
    print("40对40 Train-mean Pearson:", half_train_mean, flush=True)
    print("半分天花板 图像特异 r / top-1:", (unique_r,top1), flush=True)
    if args.output is not None:
        out=args.output.resolve()
        if out.exists():raise FileExistsError(out)
        (out/'logs').mkdir(parents=True)
        (out/'figures').mkdir()
        values={'test_train_mean_pearson':train_mean_test,
                'split40_vs40_pearson':half,
                'split40_train_mean_pearson':half_train_mean,
                'split40_image_specific_r':unique_r,
                'split40_image_specific_top1':top1}
        with (out/'results.csv').open('w',newline='') as handle:
            writer=csv.writer(handle)
            writer.writerow(['metric','value'])
            writer.writerows(values.items())
        (out/'summary.json').write_text(json.dumps({
            'status':'historical_test_diagnostic_not_sealed',
            'train_shape':list(xtrain.shape),'test_shape':list(xtest.shape),
            'values':values,'train_mean_uses_all_train_pt_not_E04_Train_only':True,
            'historical_test_pt_accessed':True,
            'half_split_is_consistency_not_strict_model_ceiling':True},indent=2)+'\n')
        (out/'config.json').write_text(json.dumps({
            'subject':'sub-08','representation':'legacy_whitened_exploratory',
            'train_pt':str(root/'train.pt'),'test_pt':str(root/'test.pt'),
            'split_seed':0,'split_repeats':[40,40],
            'metric':'per [63,250] flattened Pearson then average 200 stimuli'},indent=2)+'\n')
        (out/'run_info.json').write_text(json.dumps({'command':' '.join(sys.argv),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],
                      cwd=Path(__file__).resolve().parents[1],text=True).strip(),
            'torch':torch.__version__,'seed':0},indent=2)+'\n')
        (out/'logs/run.jsonl').write_text(json.dumps(values)+'\n')


if __name__ == "__main__":
    main()
