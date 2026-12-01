import unittest
import torch
from torch import nn
from eeg_pipeline.m1_generation import M1ImageToEEG


class FakeMapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, tokens):
        return tokens.mean(dim=(1, 2)).reshape(-1, 1, 1, 1).expand(-1, 4, 16, 63) * self.weight


class FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def decode(self, latent):
        return latent.mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1).expand(-1, 1, 63, 250) * self.weight


class InferenceContractTest(unittest.TestCase):
    def test_image_tokens_only(self):
        system = M1ImageToEEG(None, FakeMapper(), FakeVAE())
        tokens = torch.randn(3, 257, 768)
        output = system.generate_from_tokens(tokens)
        self.assertEqual(tuple(output.shape), (3, 1, 63, 250))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
