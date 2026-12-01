"""Load and use selected M1.2 rank64 EEG AE/VAE without training code imports."""
import torch
from models.m1_spatiotemporal_vae_rank64 import SpatialTemporalVAERank64
from eeg_pipeline.dpeeg import LABEL,EXPECTED_SPLIT_SHA

def load_m1_vae(checkpoint,channel_names,device='cpu'):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck.get('representation')!=LABEL or ck.get('split_sha256')!=EXPECTED_SPLIT_SHA:
        raise ValueError('checkpoint representation or E04 split mismatch')
    if list(ck['channel_names'])!=list(channel_names):
        raise ValueError('channel order differs from checkpoint')
    model=SpatialTemporalVAERank64(channel_names,variational=ck['variational']).to(device).eval()
    model.load_state_dict(ck['state_dict'],strict=True)
    for p in model.parameters():p.requires_grad_(False)
    return model,ck

@torch.no_grad()
def reconstruct(model,eeg,sample=False):
    """EEG [B,1,63,250] -> reconstructed EEG and mu/logvar."""
    if not isinstance(eeg,torch.Tensor):eeg=torch.as_tensor(eeg,dtype=torch.float32)
    dev=next(model.parameters()).device
    return model(eeg.to(dev).float(),sample=sample)
