import unittest
import torch
import tempfile
from pathlib import Path
from models.m1_spatiotemporal_vae import REGIONS,kl_loss
from models.m1_spatiotemporal_vae_rank64 import SpatialTemporalVAERank64
from eeg_pipeline.m1_vae_interface import load_m1_vae,reconstruct
from eeg_pipeline.dpeeg import LABEL,EXPECTED_SPLIT_SHA

NAMES=[name for group in REGIONS.values() for name in group]

class VAEInterfaceTest(unittest.TestCase):
    def test_shapes_decoder_is_latent_only(self):
        model=SpatialTemporalVAERank64(NAMES,variational=True,width=16)
        x=torch.randn(2,1,63,250)
        with torch.no_grad():
            mu,lv=model.encode(x)
            self.assertEqual(tuple(mu.shape),(2,4,16,63))
            self.assertEqual(tuple(lv.shape),tuple(mu.shape))
            self.assertEqual(tuple(model.decode(mu).shape),(2,1,63,250))
            a=model(x,sample=False)[0];b=model(x,sample=False)[0]
            self.assertTrue(torch.equal(a,b))
            self.assertFalse(torch.equal(model(x,sample=True)[0],model(x,sample=True)[0]))
        self.assertGreaterEqual(float(kl_loss(mu,lv)),0.)

    def test_invalid_channel_order(self):
        with self.assertRaises(ValueError):SpatialTemporalVAERank64(NAMES[:-1],variational=False)

    def test_checkpoint_interface(self):
        model=SpatialTemporalVAERank64(NAMES,variational=True,width=32)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.pt'
            torch.save({'state_dict':model.state_dict(),'channel_names':NAMES,
              'variational':True,'representation':LABEL,'split_sha256':EXPECTED_SPLIT_SHA},path)
            loaded,_=load_m1_vae(path,NAMES)
            with self.assertRaises(ValueError):load_m1_vae(path,list(reversed(NAMES)))
            with torch.no_grad():
                out,mu,lv=reconstruct(loaded,torch.zeros(1,1,63,250))
            self.assertEqual(tuple(out.shape),(1,1,63,250))
            self.assertEqual(tuple(mu.shape),(1,4,16,63))
            self.assertIsNotNone(lv)

if __name__=='__main__':unittest.main()
