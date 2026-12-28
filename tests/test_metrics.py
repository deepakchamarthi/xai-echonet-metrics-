import unittest

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from echonet_eval.metrics import (
    bdi, coverage, exact_support, frame_scores, normalize_frame, perturbations,
    regions, uniform_weighted_reference, valid_frames, weighted_iou,
)
from echonet_eval.statistics import holm, paired


class MetricVerification(unittest.TestCase):
    def test_top_k_exact_with_raster_ties(self):
        h = np.ones((112, 112))
        selected = exact_support(h).ravel()
        np.testing.assert_array_equal(np.flatnonzero(selected), np.arange(2509))

    def test_known_overlap_and_weighting(self):
        h = np.array([[1.,.4],[.8,0.]])
        support = np.array([[True,False],[True,False]])
        mask = np.array([[0,0],[1,1]],dtype=np.uint8)
        self.assertEqual(coverage(support,mask),.5)
        self.assertAlmostEqual(weighted_iou(h,support,mask),.8/3)
        disjoint = np.array([[0,1],[0,1]],dtype=np.uint8)
        self.assertEqual(weighted_iou(h,support,disjoint),0)

    def test_uniform_weighted_reference(self):
        counts = np.arange(5)
        exact = hypergeom.pmf(counts,24,8,4) @ (counts/(4+8-counts))
        self.assertAlmostEqual(uniform_weighted_reference(24,4,8,.75),.75*exact)

    def test_mask_construction_and_invalid_frames(self):
        raw = np.zeros((112,112),np.uint8)
        raw[30:80,35:75] = 1
        ring,cavity = regions(raw)
        self.assertEqual(cavity.sum(),54*44)
        self.assertEqual(ring[50,50],0)
        self.assertEqual(ring[30,35],1)
        self.assertFalse(frame_scores(np.ones_like(raw),raw,3)['valid'])
        h = normalize_frame(np.arange(raw.size,dtype=np.float32).reshape(raw.shape))
        self.assertTrue(valid_frames(h[None])[0])

    def test_bdi_absolute_difference_and_missingness(self):
        h = np.arange(16,dtype=float).reshape(1,4,4)/15
        maps = np.stack([h,h,1-h,h])
        self.assertAlmostEqual(bdi(maps), np.abs(1-2*h).mean()/3)
        maps[1] = 0
        self.assertTrue(np.isnan(bdi(maps)))
        self.assertEqual(perturbations('synthetic')[-2:], [(0,-1,2),(1,0,0)])

    def test_paired_counts_and_adjustment(self):
        a = pd.DataFrame({'x':[1.,2.,3.], 'y':[0.,2.,np.nan]})
        row = paired(a,'x','y','fixture','difference')
        self.assertEqual(row['n'],2)
        self.assertEqual(row['mean'],.5)
        result = holm(pd.DataFrame({'family':['fixture']*3,'p_value':[.04,.01,.02]}))
        np.testing.assert_allclose(result.p_holm,[.04,.03,.04])


if __name__=='__main__':
    unittest.main()
