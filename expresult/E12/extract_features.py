"""E12 frozen-image feature extraction for E04 Train/Val only."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from base.inpating_data import FoveaBlur
from eeg_pipeline.dpeeg import DPEEGProcessedDataset
from expresult.E09.train import DATA, SPLIT, DEVICE

HERE = Path(__file__).resolve().parent
IMAGES = ROOT.parent/'data/things-eeg/Image_set_Resize'
MODELS = {'RN50': ('RN50','openai'),
          'ViT-B-32': ('ViT-B-32','laion2b_s34b_b79k')}
SEED = 20261124


class ImagePairs(Dataset):
    def __init__(self, paths):
        self.paths=paths
        self.blur=FoveaBlur(224,224,51,'exp',system_g=3)
        self.normalizer=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
            mean=(.48145466,.4578275,.40821073),std=(.26862954,.26130258,.27577711))])
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        path=(IMAGES/self.paths[i]).resolve()
        try:path.relative_to(IMAGES.resolve())
        except ValueError:raise ValueError('image outside root')
        with Image.open(path) as file:
            image=file.convert('RGB')
        if image.size!=(224,224):raise ValueError(f'not 224x224: {self.paths[i]}')
        return self.normalizer(image),self.normalizer(self.blur(image))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def main():
    torch.manual_seed(SEED);started=time.perf_counter()
    train=DPEEGProcessedDataset(DATA,SPLIT,'Train')
    val=DPEEGProcessedDataset(DATA,SPLIT,'Val',loaded_data=train.loaded_data)
    paths=[str(train.images[i,0]) for i in train.image_indices]+[
        str(val.images[i,0]) for i in val.image_indices]
    assert len(paths)==14059 and len(set(paths))==len(paths)
    loader=DataLoader(ImagePairs(paths),batch_size=64,shuffle=False,num_workers=4,
                      pin_memory=DEVICE.type=='cuda')
    summary={'scope':'E04 Train+Val only','train_stimuli':len(train.image_indices),
             'val_stimuli':len(val.image_indices),'seed':SEED,
             'image_root':str(IMAGES),'image_preprocess':
             '224x224 existing resized RGB; optional FoveaBlur(224,224,51,exp,system_g=3); CLIP Normalize',
             'models':{}}
    HERE.mkdir(exist_ok=True)
    for label,(name,pretrained) in MODELS.items():
        model,_,_=open_clip.create_model_and_transforms(name,pretrained=pretrained)
        model=model.to(DEVICE).eval()
        for parameter in model.parameters():parameter.requires_grad_(False)
        original=[];blurred=[]
        with torch.no_grad():
            for batch,(raw,blur) in enumerate(loader):
                for images,store in ((raw,original),(blur,blurred)):
                    encoded=model.encode_image(images.to(DEVICE,non_blocking=True)).float()
                    encoded=torch.nn.functional.normalize(encoded,dim=-1)
                    store.append(encoded.cpu().half())
                if (batch+1)%50==0:print(label,'batches',batch+1,flush=True)
        for condition,parts in (('original',original),('blur',blurred)):
            feature=torch.cat(parts)
            assert feature.shape==(len(paths),model.visual.output_dim) and torch.isfinite(feature).all()
            dest=HERE/f'features_{label}_{condition}.pt'
            torch.save({'features':feature,'train_count':len(train.image_indices),
                        'paths_sha256':hashlib.sha256('\n'.join(paths).encode()).hexdigest()},dest)
            summary['models'][f'{label}_{condition}']={'architecture':name,'pretrained':pretrained,
                'dimension':feature.shape[1],'file':str(dest.relative_to(ROOT)),
                'sha256':sha(dest),'bytes':dest.stat().st_size}
        del model,original,blurred
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
    summary['seconds']=time.perf_counter()-started
    (HERE/'feature_info.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'models':summary['models'],'seconds':summary['seconds']},indent=2))


if __name__=='__main__':main()
