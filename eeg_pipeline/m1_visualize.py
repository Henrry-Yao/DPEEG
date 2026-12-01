"""M1.5 full-channel whitened EEG comparison plot helpers."""
from pathlib import Path
import numpy as np


def plot_full_channels(predicted, channel_names, times_seconds, output,
                       truth=None, title="EEG comparison (whitened units)"):
    """Plot every channel with one shared amplitude scale across all panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = np.asarray(predicted, dtype=np.float32)
    real = None if truth is None else np.asarray(truth, dtype=np.float32)
    times = np.asarray(times_seconds, dtype=np.float32)
    if pred.shape != (63, 250) or (real is not None and real.shape != pred.shape):
        raise ValueError("single 63x250 predicted and optional real EEG required")
    if len(channel_names) != 63 or times.shape != (250,) or not np.isfinite(pred).all():
        raise ValueError("invalid channel names, time axis, or prediction")
    if real is not None and not np.isfinite(real).all():
        raise ValueError("nonfinite real EEG")
    limit = max(float(np.max(np.abs(pred))),
                float(np.max(np.abs(real))) if real is not None else 0., 1e-6) * 1.05
    columns = 2 if real is not None else 1
    fig, axes = plt.subplots(63, columns, figsize=(14 if columns == 2 else 7, 52),
                             sharex=True, squeeze=False)
    for channel, name in enumerate(channel_names):
        if real is not None:
            axes[channel, 0].plot(times, real[channel], lw=.5, color="#1f77b4")
            axes[channel, 0].set_ylabel(str(name), rotation=0, labelpad=20, fontsize=7)
            axes[channel, 0].set_ylim(-limit, limit)
            axes[channel, 1].plot(times, pred[channel], lw=.5, color="#d62728")
            axes[channel, 1].set_ylim(-limit, limit)
        else:
            axes[channel, 0].plot(times, pred[channel], lw=.5, color="#d62728")
            axes[channel, 0].set_ylabel(str(name), rotation=0, labelpad=20, fontsize=7)
            axes[channel, 0].set_ylim(-limit, limit)
        for axis in axes[channel]:
            axis.tick_params(labelsize=6, length=2)
    axes[0, 0].set_title("Real" if real is not None else "Generated")
    if real is not None:
        axes[0, 1].set_title("Generated")
    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
    fig.suptitle(title, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .97))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=120)
    plt.close(fig)
    return {"output": str(output.resolve()), "shared_y_limit": limit,
            "channel_count": 63, "signal_unit": "whitened_unitless"}


def plot_real_first_mean(real,first,generated_mean,channel_names,times_seconds,output,
                         title="Real, one generated draw, and generated mean"):
    """All 63 electrodes, three columns, one shared signal scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    signals=[np.asarray(item,dtype=np.float32) for item in (real,first,generated_mean)]
    times=np.asarray(times_seconds,dtype=np.float32)
    if any(item.shape!=(63,250) or not np.isfinite(item).all() for item in signals):
        raise ValueError("three finite [63,250] EEG signals required")
    if len(channel_names)!=63 or times.shape!=(250,) or not np.isfinite(times).all():
        raise ValueError("invalid channel names or time axis")
    limit=max(float(np.max(np.abs(item))) for item in signals)
    limit=max(limit,1e-6)*1.05
    fig,axes=plt.subplots(63,3,figsize=(20,52),sharex=True)
    for channel,name in enumerate(channel_names):
        for column,(item,color) in enumerate(zip(signals,("#1f77b4","#d62728","#2ca02c"))):
            axis=axes[channel,column]
            axis.plot(times,item[channel],lw=.5,color=color)
            axis.set_ylim(-limit,limit)
            axis.tick_params(labelsize=6,length=2)
        axes[channel,0].set_ylabel(str(name),rotation=0,labelpad=20,fontsize=7)
    for axis,label in zip(axes[0],("Real stimulus mean","One generated draw","Generated mean")):
        axis.set_title(label)
    for axis in axes[-1]:axis.set_xlabel("Time (s)")
    fig.suptitle(title, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .97))
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    fig.savefig(output,dpi=120)
    plt.close(fig)
    return {"output":str(output.resolve()),"shared_y_limit":limit,
            "channel_count":63,"signal_unit":"whitened_unitless"}
