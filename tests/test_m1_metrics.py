import unittest
import torch
from eeg_pipeline.m1_metrics import (score_rows,evaluate_views,evaluate_generation,
    fixed_image_mismatch,image_specific_scores,StreamingGenerationEvaluator)
from eeg_pipeline.m1_metrics import (synchronization_likelihood_matrix,
    score_synchronization_likelihood,score_sl_structure_mae)

class MetricProtocolTest(unittest.TestCase):
    def test_known_flattened_scores(self):
        x=torch.arange(100.).reshape(1,2,50)
        row,flags=score_rows(x,x,prediction_ids=[1],truth_ids=[1],
             unit='whitened_unitless',channels=2,length=50)
        for key in ('mse','psd_log10_mae_2_30'):
            self.assertAlmostEqual(row[key].item(),0,places=6)
        for key in ('pearson','cosine','r2','channel_pearson','spatial_cov_cosine'):
            self.assertAlmostEqual(row[key].item(),1,places=5)
        self.assertEqual(flags['zero_flat_norm'],0)

    def test_zero_and_constant(self):
        z=torch.zeros(1,2,50);o=torch.ones_like(z)
        row,flags=score_rows(z,o,prediction_ids=[0],truth_ids=[0],
             unit='whitened_unitless',channels=2,length=50,train_mean=z[0])
        self.assertEqual(row['mse'].item(),1.)
        self.assertEqual(row['pearson'].item(),0.)
        self.assertEqual(row['cosine'].item(),0.)
        self.assertEqual(row['r2'].item(),0.)
        self.assertEqual(flags['zero_flat_variance'],1)
        self.assertEqual(flags['zero_flat_norm'],1)
        self.assertEqual(flags['zero_channel_variance'],2)

    def test_pairing_shape_unit(self):
        x=torch.zeros(2,2,50)
        for kw in ({'prediction_ids':[1,2],'truth_ids':[2,1],'unit':'whitened_unitless'},
                   {'prediction_ids':[1,2],'truth_ids':[1,2],'unit':'microvolt'},
                   {'prediction_ids':[1,2],'truth_ids':[1,2],'unit':'whitened_unitless','prediction_unit':'microvolt'}):
            with self.assertRaises(ValueError):score_rows(x,x,channels=2,length=50,**kw)
        with self.assertRaises(ValueError):score_rows(x,x[:1],prediction_ids=[1,2],truth_ids=[1],
             unit='whitened_unitless',channels=2,length=50)

    def test_views_and_generated_mean(self):
        x=torch.arange(100.).reshape(1,1,2,50).repeat(2,4,1,1)
        v=evaluate_views(x,x,[10,20],unit='whitened_unitless')
        self.assertEqual(v['single_trial']['n'],8)
        self.assertEqual(v['stimulus_mean']['n'],2)
        self.assertAlmostEqual(v['single_trial']['mse'],0.)
        draws=x[:,:2].clone();draws[:,1]+=2
        g=evaluate_generation(draws,x,[10,20],unit='whitened_unitless')
        self.assertAlmostEqual(g['generated_sample_vs_true_mean']['mse'],2.)
        self.assertAlmostEqual(g['generated_mean_vs_true_mean']['mse'],1.)

    def test_fixed_image_mismatch(self):
        a=fixed_image_mismatch(list(range(17)),seed=123)
        b=fixed_image_mismatch(list(range(17)),seed=123)
        self.assertTrue((a==b).all())
        self.assertTrue((a!=torch.arange(17).numpy()).all())
        self.assertEqual(set(a),set(range(17)))

    def test_image_specific_and_streaming_80_draws(self):
        generator=torch.Generator().manual_seed(23)
        stimulus=torch.randn(3,63,250,generator=generator)
        truth=stimulus[:,None]+.1*torch.randn(3,80,63,250,generator=generator)
        draws=stimulus[:,None]+.2*torch.randn(3,80,63,250,generator=generator)
        ids=[4,9,20]
        exact=evaluate_generation(draws,truth,ids,unit='whitened_unitless')
        online=StreamingGenerationEvaluator(truth,ids,expected_draws=80,unit='whitened_unitless')
        for start in range(0,80,7):
            online.update(draws[:,start:start+7])
        result=online.finalize()
        for view in ('generated_sample_vs_true_mean','generated_mean_vs_true_mean'):
            for metric in ('mse','pearson','cosine','psd_log10_mae_2_30'):
                self.assertAlmostEqual(result[view][metric],exact[view][metric],places=5)
        self.assertEqual(result['draws_per_stimulus'],80)
        self.assertEqual(result['true_repeats_per_stimulus'],80)
        self.assertGreater(result['generated_trial_variance_ratio'],0)
        specific=image_specific_scores(stimulus,stimulus,ids)
        self.assertAlmostEqual(specific['specific_pearson'],1.,places=5)
        self.assertEqual(specific['specific_top1'],1.)
        self.assertEqual(specific['candidate_images'],3)
        incomplete=StreamingGenerationEvaluator(truth,ids,expected_draws=80,unit='whitened_unitless')
        incomplete.update(draws[:,:1])
        with self.assertRaises(ValueError):incomplete.finalize()

    def test_short_window_pairwise_sl(self):
        generator=torch.Generator().manual_seed(7)
        x=torch.randn(63,250,generator=generator).numpy()
        x[1]=x[0]
        matrix=synchronization_likelihood_matrix(x)
        self.assertEqual(matrix.shape,(63,63))
        self.assertTrue(torch.isfinite(torch.from_numpy(matrix)).all())
        self.assertAlmostEqual(float(matrix[0,1]),1.,places=6)
        self.assertTrue((matrix==matrix.T).all())
        self.assertLess(float(matrix[0,2]),.5)
        sl=score_synchronization_likelihood(x[None],x[None])
        self.assertAlmostEqual(sl[0],1.,places=7)
        err=score_sl_structure_mae(x[None],x[None])
        self.assertAlmostEqual(err[0],0.,places=7)
        self.assertEqual(score_synchronization_likelihood(
            torch.zeros(1,63,250),torch.zeros(1,63,250))[0],0.)

if __name__=='__main__':unittest.main()
