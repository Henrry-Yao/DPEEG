"""M1.2 revised local spatial projection with independent basis per feature map.

Kept separate from the initial rank-16 attempt for checkpoint compatibility.
"""
import torch
from torch import nn
from .m1_spatiotemporal_vae import SpatialTemporalVAE,masks

class FeaturewiseRegionProjection(nn.Module):
    def __init__(self,mask,width,reverse=False):
        super().__init__()
        matrix=mask.T if reverse else mask
        self.register_buffer('mask',matrix)
        self.weight=nn.Parameter(torch.randn(width,*matrix.shape)*.02)
    def forward(self,x):
        return torch.einsum('bcst,cks->bckt',x,self.weight*self.mask[None])

class SpatialTemporalVAERank64(SpatialTemporalVAE):
    def __init__(self,channel_names,variational=True,width=32):
        super().__init__(channel_names,variational,width)
        pool,_=masks(channel_names)
        self.spatial_down=FeaturewiseRegionProjection(pool,width)
        self.spatial_up=FeaturewiseRegionProjection(pool,width,reverse=True)
