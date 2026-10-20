import unittest

import torch

from base.diffusion import DiffusionModel, DiffusionPriorImgEEG


def small_prior():
    return DiffusionPriorImgEEG(
        embed_dim=8, cond_dim=8, hidden_dim=[32, 16],
        time_embed_dim=32, dropout=0.0,
    )


class DiffusionSmokeTest(unittest.TestCase):
    def test_dropped_condition_matches_unconditional_branch(self):
        prior = small_prior().eval()
        x = torch.randn(4, 8)
        t = torch.full((4,), 5, dtype=torch.long)
        condition = torch.randn(4, 8)

        with torch.no_grad():
            unconditional = prior(x, t, None)
            dropped = prior(x, t, condition, cond_mask=torch.zeros(4, 1))

        torch.testing.assert_close(dropped, unconditional)

    def test_training_and_batched_sampling(self):
        model = DiffusionModel(
            img_feat_dim=8, eeg_feat_dim=8, timesteps=10,
            cond_drop_prob=0.5, num_inference_steps=2,
        )
        model.prior = small_prior()
        model.train()
        image = torch.randn(32, 8)
        eeg = torch.randn(32, 8)
        observed_masks = []
        original_forward = model.prior.forward

        def capture_mask(x, t, c=None, cond_mask=None):
            observed_masks.append(cond_mask)
            return original_forward(x, t, c, cond_mask)

        model.prior.forward = capture_mask
        torch.manual_seed(7)
        prediction, noise = model(image, eeg)
        self.assertEqual(prediction.shape, noise.shape)
        mask = observed_masks[0]
        self.assertTrue((mask == 0).any())
        self.assertTrue((mask == 1).any())

        model.eval()
        with torch.no_grad():
            generated = model(image[:2])
        self.assertEqual(generated.shape, (2, 8))
        self.assertTrue(torch.isfinite(generated).all())
        torch.testing.assert_close(generated.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
