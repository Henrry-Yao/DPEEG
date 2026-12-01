import unittest
import torch
from models.m1_residual_diffusion import ConditionalResidualDenoiser, DiffusionSchedule, ddim_sample


class ResidualDiffusionContractTest(unittest.TestCase):
    def test_noise_prediction_and_sampling_shapes(self):
        model = ConditionalResidualDenoiser(width=16)
        torch.nn.init.normal_(model.output[-1].weight, std=.01)
        schedule = DiffusionSchedule(steps=10)
        z = torch.randn(2, 4, 16, 63)
        visual = torch.randn(2, 257, 768)
        steps = torch.tensor([2, 7])
        noisy, target = schedule.noisy(z, steps)
        pred = model(noisy, steps, visual, torch.zeros_like(z))
        self.assertEqual(tuple(pred.shape), tuple(target.shape))
        pooled = model(noisy, steps, visual.mean(1), torch.zeros_like(z))
        self.assertTrue(torch.allclose(pred, pooled, atol=1e-6))
        (pred - target).square().mean().backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        samples = ddim_sample(model.eval(), schedule, visual, z,
                              sample_steps=4, generator=torch.Generator().manual_seed(1))
        self.assertEqual(tuple(samples.shape), (2, 4, 16, 63))
        self.assertTrue(torch.isfinite(samples).all())


if __name__ == "__main__":
    unittest.main()
