import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from echonet_eval.attribution import GradCAM, IGMaps
from echonet_eval.evaluate import append, export, inference, init_store, jobs_for_video, score_frames
from echonet_eval.model import EFRegressor


class ToyLVEF(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer2 = nn.Sequential(nn.Identity(), nn.Module())
        self.backbone.layer2[1].conv2 = nn.Conv3d(1,1,1,bias=False)
        with torch.no_grad():
            self.backbone.layer2[1].conv2.weight.fill_(2.)

    def forward(self, x):
        y = self.backbone.layer2[1].conv2(x)
        y += x
        return y.mean((1,2,3,4)), y


class EvaluationVerification(unittest.TestCase):
    def test_model_structure(self):
        m = EFRegressor()
        self.assertEqual(m.backbone.stem[0].in_channels,1)
        self.assertEqual(m.backbone.stem[0].kernel_size,(3,7,7))
        self.assertIsInstance(m.backbone.fc,nn.Identity)
        self.assertEqual(m.head[-1].out_features,1)

    def test_attribution_endpoints(self):
        x = torch.arange(8,dtype=torch.float32).reshape(1,1,2,2,2)
        method = GradCAM(ToyLVEF())
        try:
            heat, prediction = method(x)
            np.testing.assert_allclose(heat, x[:,0].numpy()*3/8)
            np.testing.assert_allclose(prediction, [10.5])
        finally:
            method.close()
        ig = IGMaps(ToyLVEF(), steps=32)
        heat, prediction = ig(x)
        np.testing.assert_allclose(heat, x[:,0].numpy()*3/8, atol=1e-6)
        self.assertLess(ig.absolute_residual,1e-5)

    def test_intersection_of_temporal_grids(self):
        grids = jobs_for_video('temporal',SimpleNamespace(anchor=7))
        shared = set(grids[0][1]).intersection(*(g for _,g in grids))
        self.assertIn(7,shared)
        self.assertEqual([len(g) for _,g in grids],[32]*3)
        h = np.arange(112*112,dtype=float).reshape(112,112)/(112*112)
        raw = np.zeros((112,112),np.uint8)
        raw[20:60,20:60] = 1
        row, frames = score_frames(np.stack([h,h]),[2,7],{7:(raw,'ED'),8:(raw,'ES')},reference=False,radius=2)
        self.assertEqual(row['evaluable_frames'],1)
        self.assertEqual([f['source_frame'] for f in frames],[7])

    def test_output_resume_and_export(self):
        with tempfile.TemporaryDirectory() as path:
            path = Path(path)
            manifest = {'mode':'fixture'}
            journal = init_store(path/'results.sqlite3',manifest)
            append(journal,'fixture',{'video_id':'synthetic','lfor':.5,'bdi':np.nan})
            journal.close()
            journal = init_store(path/'results.sqlite3',manifest)
            export(journal,path)
            journal.close()
            results = pd.read_csv(path/'scores.csv')
            self.assertEqual(len(results),1)
            self.assertTrue(pd.isna(results.bdi.iat[0]))
            with self.assertRaises(ValueError):
                init_store(path/'results.sqlite3',{'mode':'different'})

    def test_main_and_ig_execution_on_synthetic_video(self):
        image = np.arange(16*16,dtype=np.uint8).reshape(16,16)
        clip = np.stack([np.roll(image,t % 4,axis=0) for t in range(32)])
        mask = np.zeros(image.shape,np.uint8)
        mask[4:12,4:12] = 1
        data = SimpleNamespace(annotations=lambda _: {3:(mask,'ES')},
                               frames=lambda _,indices:clip[list(indices)])
        cohort = pd.DataFrame([dict(video_id='synthetic',split='val',stratum='>50',ef_true=52.)])
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder, patch('echonet_eval.evaluate.make_model',side_effect=lambda *a,**k:ToyLVEF()):
            for mode, expected in [('main',1),('ig',2)]:
                path = Path(folder)/mode
                path.mkdir()
                store = init_store(path/'evaluation.sqlite3',{'mode':mode})
                inference(store,data,cohort,mode,None,'cpu',[],False)
                inference(store,data,cohort,mode,None,'cpu',[],False)
                export(store,path)
                store.close()
                table = pd.read_csv(path/'scores.csv')
                self.assertEqual(len(table),expected)
                self.assertTrue(table.evaluable_frames.eq(1).all())
                self.assertTrue(np.isfinite(table.bdi).all())


if __name__=='__main__':
    unittest.main()
