"""Regression checks for validation planning and future-run statistics."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from audio_medusa import evaluation, training
from audio_medusa.analysis import holm_adjust, paired_analysis, verifier_analysis

ROOT = Path(__file__).resolve().parents[1]


class ValidationPlan(unittest.TestCase):
    def test_fixed_development_modes(self):
        path = ROOT / "scripts/gpu_validation.py"
        spec = importlib.util.spec_from_file_location("gpu_validation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        grid = json.loads(module.GRID.read_text())
        self.assertEqual(len(grid["experiments"]), 2)
        self.assertEqual(len(grid["control_refs"]), 2)
        lengths = pd.read_csv(ROOT / "data/historical_reference_lengths.csv").set_index("File")
        for mode, config in module.MODES.items():
            self.assertTrue(all(evaluation.split_of(evaluation.speaker_of(f + ".wav")) == "dev"
                                for f in config["files"]))
            self.assertGreater(lengths.loc[config["files"], "Source_Seconds"].max(), 12)
            command = module.command(config, Path("test-run"))
            self.assertIn("cuda", command)
            self.assertIn("resemblyzer", command)
            self.assertIn("MP3", command)
            self.assertEqual(config["seeds"], "42")
            self.assertEqual(len(module.CONTROLS), 6)
            for name, iterations in config["iterations"].items():
                self.assertEqual(iterations, 2 if mode == "CUDA_PREFLIGHT" else grid["experiments"][name]["iterations"])
                self.assertEqual(grid["experiments"][name]["pesq_min"], 3)
                self.assertEqual(grid["experiments"][name]["snr_min"], 20)

    def test_identity_fallback_is_separate_from_a_quality_gated_perturbation(self):
        torch.manual_seed(1)
        original = torch.rand(1, 4096) * .5 - .25

        class Verifier:
            def encode_batch(self, x):
                return torch.stack([x[:, ::2].mean(), x.square().mean()])[None]

        v = Verifier()
        ctx = {"verifiers": {"v": v}, "embs_orig": {"v": v.encode_batch(original)},
               "train_sets": {"base": ["v"]}}
        config = {"model_type": "delta_only", "iterations": 2, "cosine_embed": 1,
                  "snr_min": 20, "pesq_min": 3, "max_perturb_ratio": .1}
        with patch.object(training, "pesq_wb", return_value=2.9):
            result, info = training.train_one(original, config, ctx)
        self.assertEqual(info["selected"], "fallback_identity")
        self.assertFalse(info["nontrivial_gate_pass"])
        self.assertFalse(info["nontrivial"])
        torch.testing.assert_close(result, original)
        self.assertGreater(info["pesq_checks"], 0)


class ProspectiveStatistics(unittest.TestCase):
    def setUp(self):
        self.manifest = {"experiments": {"add": {"model_type": "delta_only"},
                                         "sf": {"model_type": "sf_only"}},
                         "conditions": {"add": {"kind": "method"}, "sf": {"kind": "method"}}}
        quality, clones, scores = [], [], []
        for speaker in ("a", "b", "c"):
            for condition, drop in (("add", .4), ("sf", .2)):
                key = {"Speaker": speaker, "File": speaker + "_0", "Seed": 42,
                       "Condition": condition, "Split": "dev"}
                quality.append({**key, "PESQ": 2.9999 if speaker == "c" and condition == "add" else 3.2,
                                "SNR_dB": 21, "STOI": .97, "WER": 0,
                                "Nontrivial": speaker != "b"})
                for cloner in ("XTTS", "YourTTS"):
                    trial = {**key, "Cloner": cloner, "Text": 0}
                    clones.append({**trial, "Norm_Drop_heldout": drop, "ASR_heldout": 0})
                    for verifier in ("wavlm_sv", "resemblyzer"):
                        scores.append({**trial, "Verifier": verifier, "Group": "heldout",
                                       "CleanCloneCosine": .8, "ProtectedCloneCosine": .8 - drop,
                                       "Threshold": .5, "ImpostorMean": .1})
        # Unpaired clone must never be included.
        clones.append({**clones[0], "File": "unpaired", "Norm_Drop_heldout": -1})
        self.q, self.c, self.scores = map(pd.DataFrame, (quality, clones, scores))

    def test_prespecified_holm_family_keeps_undefined_tests(self):
        np.testing.assert_allclose(holm_adjust([.01, np.nan, .03], include_missing=True), [.03, np.nan, .06])

    def test_direct_paired_comparison_and_raw_quality_gate(self):
        paired, matches = paired_analysis(self.q, self.c, self.manifest, "dev", prospective=True)
        row = paired[(paired.metric == "Norm_Drop_heldout") & (paired.subset == "all_pairs")].iloc[0]
        self.assertEqual(row.comparison, "additive_vs_source_filter")
        self.assertAlmostEqual(row.mean_diff, .2)
        self.assertEqual(row.n_trial_pairs, 6)
        row = paired[(paired.metric == "Norm_Drop_heldout") & (paired.subset == "both_quality_gates")].iloc[0]
        self.assertEqual(row.n_speakers, 2)
        row = paired[(paired.metric == "Norm_Drop_heldout") &
                     (paired.subset == "both_nontrivial_and_quality_gated")].iloc[0]
        self.assertEqual(row.n_speakers, 1)
        self.assertEqual(matches.both_quality_gates.iloc[0], 2)

    def test_verifier_specific_cloner_and_baseline_rejection(self):
        with TemporaryDirectory() as temp:
            verifier_analysis(self.scores, self.q, self.manifest, Path(temp))
            paired = pd.read_csv(Path(temp) / "paired_effects_by_verifier.csv")
            rows = paired[(paired.metric == "Cosine_Drop") & (paired.split == "dev") &
                          (paired.subset == "all_pairs")]
            self.assertEqual(len(rows), 4)
            np.testing.assert_allclose(rows.mean_diff, .2)
            self.assertEqual(set(rows.Group), {"heldout"})
            summary = pd.read_csv(Path(temp) / "summary_by_verifier.csv")
            rows = summary[(summary.metric == "New_Rejection_Given_Accepted") &
                           (summary.split == "dev") & (summary.Condition == "add")]
            self.assertEqual(len(rows), 4)
            np.testing.assert_allclose(rows["mean"], 1)


if __name__ == "__main__":
    unittest.main()
