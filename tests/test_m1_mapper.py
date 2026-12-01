import unittest
import torch

from models.m1_crossmodal_mapper import ImageToEEGMeanLatent


class MapperContractTest(unittest.TestCase):
    def test_token_to_eeg_and_gradient(self):
        model = ImageToEEGMeanLatent(layers=1, width=48, heads=6)
        tokens = torch.randn(2, 257, 768)
        output = model(tokens)
        self.assertEqual(tuple(output.shape), (2, 4, 16, 63))
        output.square().mean().backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 256, 768))


if __name__ == "__main__":
    unittest.main()
