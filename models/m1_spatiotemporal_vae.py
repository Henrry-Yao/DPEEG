"""M1.2 region-constrained spatiotemporal AE/VAE for 63x250 whitened EEG.

Regions are defined by 10-10 channel names, not by array index adjacency.
No decoder skip receives the input EEG. Latent is [B,4,16,63].
"""
import torch
from torch import nn
from torch.nn import functional as F

REGIONS={
 'frontal':'Fp1 Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 F2 F4 F6 F8 FC5 FC3 FC1 FCz FC2 FC4 FC6'.split(),
 'central':'C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6'.split(),
 'temporal':'FT9 FT7 FT8 FT10 T7 T8 TP9 TP7 TP8 TP10'.split(),
 'parietal':'P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8'.split(),
 'occipital':'O1 Oz O2'.split()}
ANCHORS={'frontal':5,'central':4,'temporal':2,'parietal':4,'occipital':1}

def masks(channel_names):
    names=list(channel_names)
    if len(names)!=63 or len(set(names))!=63 or set(names)!={n for group in REGIONS.values() for n in group}:
        raise ValueError('63 channel names must match supported 10-10 montage')
    rows=[];region_index=[]
    for r,(region,labels) in enumerate(REGIONS.items()):
        for _ in range(ANCHORS[region]):
            rows.append([int(name in labels) for name in names]);region_index.append(r)
    pool=torch.tensor(rows,dtype=torch.float32)
    # Latent mixing is limited to the same or neighboring broad regions.
    adjacent={(0,1),(1,2),(1,3),(2,3),(3,4)}
    mix=torch.tensor([[int(a==b or (min(a,b),max(a,b)) in adjacent)
         for b in region_index] for a in region_index],dtype=torch.float32)
    return pool,mix

class RegionProjection(nn.Module):
    def __init__(self,mask,reverse=False):
        super().__init__()
        matrix=mask.T if reverse else mask
        self.register_buffer('mask',matrix)
        self.weight=nn.Parameter(torch.randn_like(matrix)*.02)
    def forward(self,x):
        return torch.einsum('bcst,ks->bckt',x,self.weight*self.mask)

class STBlock(nn.Module):
    def __init__(self,width,spatial_mask=None):
        super().__init__()
        self.norm=nn.GroupNorm(8,width)
        self.temporal=nn.Conv2d(width,width,(1,5),padding=(0,2),groups=width)
        self.point=nn.Conv2d(width,width,1)
        if spatial_mask is not None:
            self.register_buffer('spatial_mask',spatial_mask)
            self.spatial=nn.Parameter(torch.zeros_like(spatial_mask))
        else:self.spatial=None
    def forward(self,x):
        h=self.point(self.temporal(F.silu(self.norm(x))))
        if self.spatial is not None:
            h=h+torch.einsum('bcst,ks->bckt',h,self.spatial*self.spatial_mask)
        return x+h

class SpatialTemporalVAE(nn.Module):
    def __init__(self,channel_names,variational=True,width=32):
        super().__init__()
        pool,mix=masks(channel_names)
        self.variational=variational
        self.register_buffer('channel_mask',pool)
        self.encoder_time=nn.Sequential(
            nn.Conv2d(1,width//2,(1,9),stride=(1,2),padding=(0,4)),nn.GELU(),
            nn.Conv2d(width//2,width,(1,5),stride=(1,2),padding=(0,2)),nn.GELU(),
            STBlock(width),STBlock(width))
        self.spatial_down=RegionProjection(pool)
        self.encoder_latent=STBlock(width,mix)
        self.mu=nn.Conv2d(width,4,1)
        self.logvar=nn.Conv2d(width,4,1) if variational else None
        self.decoder_in=nn.Conv2d(4,width,1)
        self.decoder_latent=STBlock(width,mix)
        self.spatial_up=RegionProjection(pool,reverse=True)
        self.decoder_time=nn.Sequential(STBlock(width),
            nn.Conv2d(width,width//2,(1,5),padding=(0,2)),nn.GELU(),
            nn.Conv2d(width//2,1,(1,9),padding=(0,4)))

    def encode(self,x):
        if x.ndim!=4 or x.shape[1:]!=(1,63,250):raise ValueError('EEG must be [B,1,63,250]')
        h=self.encoder_latent(self.spatial_down(self.encoder_time(x)))
        mu=self.mu(h)
        if mu.shape[1:]!=(4,16,63):raise ValueError('latent shape mismatch')
        logvar=self.logvar(h).clamp(-12,8) if self.logvar is not None else None
        return mu,logvar

    def decode(self,z):
        if z.ndim!=4 or z.shape[1:]!=(4,16,63):raise ValueError('latent must be [B,4,16,63]')
        h=self.spatial_up(self.decoder_latent(self.decoder_in(z)))
        h=F.interpolate(h,size=(63,250),mode='bilinear',align_corners=False)
        y=self.decoder_time(h)
        if y.shape[1:]!=(1,63,250):raise ValueError('decoder shape mismatch')
        return y

    def forward(self,x,sample=None):
        mu,logvar=self.encode(x)
        if sample is None:sample=self.variational and self.training
        z=mu+torch.exp(.5*logvar)*torch.randn_like(mu) if sample and logvar is not None else mu
        return self.decode(z),mu,logvar

def kl_loss(mu,logvar):
    if logvar is None:return mu.new_zeros(())
    return -.5*(1+logvar-mu.square()-logvar.exp()).mean()
