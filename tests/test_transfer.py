import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
import torch
from audio_medusa import transfer as t

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_clones import sign_flip, analyze


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.linspace(-.5,.5,3201).reshape(1,-1)

    def test_projection(self):
        y = t.project(self.x,torch.ones_like(self.x)*5,20.)
        self.assertGreaterEqual(t.snr_db(self.x,y),20.)
        self.assertLessEqual(y.abs().max(),1.)

    def test_odd_length(self):
        with patch.object(t,'pesq_wb',return_value=3.5):
            y = t.gated_bandwidth(self.x)
        self.assertEqual(y.shape,self.x.shape)
        self.assertGreaterEqual(t.snr_db(self.x,y),20.)

    def test_quality_unavailable(self):
        with patch.object(t,'pesq_wb',return_value=float('nan')):
            self.assertTrue(torch.equal(self.x,t.gated_bandwidth(self.x)))

    def test_disallow_scoring_encoder(self):
        with self.assertRaisesRegex(ValueError,'training encoders'):
            t.paired_edit(self.x,{'ecapa':None,'wavlm_sv':None},{},[])

    def test_silence(self):
        with self.assertRaisesRegex(ValueError,'Invalid reference'):
            t.paired_edit(self.x*0,{},{},[])

    def test_flip(self):
        self.assertEqual(sign_flip([1,1,1,1]),.125)
        self.assertEqual(sign_flip([0]*10),1)
        self.assertEqual(sign_flip([-1,2]),sign_flip([1,-2]))
        with self.assertRaises(ValueError):
            sign_flip([1,np.nan])
