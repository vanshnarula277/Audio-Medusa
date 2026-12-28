import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from audio_medusa.analysis import analyze, bootstrap, holm_adjust
from audio_medusa import benchmark, evaluation, models, training, references
from audio_medusa.run_state import RunState
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/archive/completed_30_speaker"


class ArchivedEvidence(unittest.TestCase):
    def test_hashes(self):
        hashes = json.loads((ROOT / "results/archive/SHA256.json").read_text())
        for filename, expected in hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest(), expected)

    def test_holm_and_intervals(self):
        np.testing.assert_allclose(holm_adjust([.04, .01, .03, np.nan]), [.06, .03, .06, np.nan])
        np.testing.assert_allclose(bootstrap([2, 2, 2]), [2, 2, 2])

    def test_archive_reanalysis(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            result = analyze(ARCHIVE, output, plots=False)
            self.assertEqual(result, {"quality_rows": 1560, "clone_rows": 1560, "cloners": ["XTTS"], "speakers": 30})
            for split in ("all", "dev", "test"):
                regenerated = pd.read_csv(output / f"summary_{split}.csv").set_index("Condition").sort_index()
                archived = pd.read_csv(ARCHIVE / f"summary_{split}_cloners-all.csv").set_index("Condition").sort_index()
                cols = ["PESQ", "STOI", "SNR_dB", "WER", "Norm_Drop_seen", "Norm_Drop_heldout", "ASR_seen", "ASR_heldout"]
                np.testing.assert_allclose(regenerated[cols], archived[cols], atol=1e-12)
            paired = pd.read_csv(output / "paired_effects.csv")
            row = paired[(paired.split == "test") & (paired.metric == "Norm_Drop_heldout") &
                         (paired.subset == "all_pairs") & paired.control.str.startswith("CTL_White_Noise__DELTA")].iloc[0]
            self.assertAlmostEqual(row.mean_diff, .1048687269)
            self.assertLess(row.holm_p, .05)


class SignalChain(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.x = torch.rand(1, 4097) * .7 - .35
        self.rms = self.x.square().mean().sqrt()

    def test_roundtrip_and_gradients_for_all_models(self):
        for kind in ("sf_only", "hybrid", "delta_only", "phase_mag", "phase_mag_hybrid", "smooth_phase_mag"):
            with self.subTest(kind=kind):
                config = {"model_type": kind, "use_sf": True}
                model, _ = training.build_model(config, self.x.shape[-1], "cpu")
                y = training.run_model(model, kind, self.x, self.rms)
                torch.testing.assert_close(y, self.x, atol=1e-6, rtol=1e-5)
                (y * torch.randn_like(y)).sum().backward()
                for parameter in model.perturb_params():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum(), 0)

    def test_projection_covers_source_filter_and_additive_terms(self):
        for kind in ("sf_only", "hybrid", "delta_only", "phase_mag", "smooth_phase_mag"):
            with self.subTest(kind=kind):
                config = {"model_type": kind, "use_sf": True, "max_perturb_ratio": .9}
                mod, _ = training.build_model(config, self.x.shape[-1], "cpu")
                with torch.no_grad():
                    for parameter in mod.perturb_params():
                        parameter.normal_(std=.5)
                self.assertTrue(training.project_to_snr(mod, kind, self.x, self.rms, 25))
                output = training.run_model(mod, kind, self.x, self.rms).clamp(-1, 1)
                self.assertGreaterEqual(training.snr_db(self.x, output).item(), 25)

    def test_silent_audio_has_finite_output(self):
        model = models.AdaptiveSourceFilterModule()
        silent = torch.zeros(1, 2048)
        torch.testing.assert_close(model(silent), silent)

    def test_phase_endpoints_and_exact_mask(self):
        value = models.real_signal_phase(torch.ones(1, 3, 2), 4)
        torch.testing.assert_close(value[0, :, 0], torch.tensor([0., 1., 0.]))
        model = models.SmoothPhaseAttacker(4096, protect_below_hz=300)
        freq = torch.fft.rfftfreq(1024, d=1 / 16000)
        torch.testing.assert_close(model.freq_mask.bool().flatten(), freq >= 300)

    def test_whisper_frontend_matches_project_dependency(self):
        from whisper import log_mel_spectrogram
        x = training._pad30(self.x).requires_grad_()
        observed = training._differentiable_log_mel(x, 80, "cpu")
        expected = log_mel_spectrogram(x.squeeze(0).detach())
        torch.testing.assert_close(observed.squeeze(0), expected)
        observed.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum(), 0)

    def test_end_to_end_optimization_with_toy_verifier(self):
        class Verifier:
            def encode_batch(self, x):
                return torch.stack([x[:, ::2].mean(), x.square().mean()]).unsqueeze(0)

        verifier = Verifier()
        context = {"verifiers": {"toy": verifier}, "embs_orig": {"toy": verifier.encode_batch(self.x)},
                   "train_sets": {"base": ["toy"]}}
        config = {"model_type": "delta_only", "iterations": 5, "cosine_embed": 1,
                  "snr_min": 25, "max_perturb_ratio": .4}
        output, info = training.train_one(self.x, config, context)
        self.assertEqual(info["selected"], "gated")
        self.assertGreaterEqual(info["final_snr"], 25)
        self.assertGreater(torch.linalg.norm(output - self.x), 0)

    def test_float_audio_and_resampling(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "stereo.wav"
            sf.write(p, np.ones((8000, 2), dtype="float32") * [0.2, -0.1], 8000, subtype="FLOAT")
            x = evaluation.load_wav(p, "cpu")
            self.assertEqual(x.shape, (1, 16000))
            self.assertAlmostEqual(float(x[:, 100:-100].mean()), .05, places=4)
            benchmark.save_audio(p, x)
            np.testing.assert_array_equal(sf.read(p, dtype="float32")[0], x.numpy().ravel())


class EvaluationAndIntegration(unittest.TestCase):
    def test_eer_separated_reversed_and_tied(self):
        self.assertEqual(evaluation.eer_threshold([.8, .9], [.1, .2])[1], 0)
        self.assertEqual(evaluation.eer_threshold([.1], [.9])[1], 1)
        self.assertEqual(evaluation.eer_threshold([.5], [.5])[1], .5)

    def test_undefined_normalized_drop_keeps_rejection(self):
        row = evaluation.drop_metrics({"e": .1}, {"e": .1}, {"e": {"imp_mean": .2, "thr": .4}}, {"g": ["e"]})
        self.assertNotIn("Norm_Drop_g", row)
        self.assertEqual(row["ASR_g"], 1)

    def test_paired_trials_exclude_unpaired_utterance(self):
        rows = []
        for spk in range(3):
            for method, score in [("a", .4), ("b", .2)]:
                rows.append({"Speaker": spk, "File": f"{spk}_0", "Condition": method, "metric": score})
            rows.append({"Speaker": spk, "File": f"{spk}_1", "Condition": "a", "metric": -1})
        result = evaluation.paired_vs_control(pd.DataFrame(rows), "a", "b", "metric")
        self.assertAlmostEqual(result["mean_diff"], .2)

    def test_coqui_manager_device_and_language(self):
        manager = SimpleNamespace(encoder=Mock())
        tts = SimpleNamespace(is_multi_lingual=True, tts_to_file=Mock(),
                              synthesizer=SimpleNamespace(use_cuda=False, speaker_manager=manager,
                                                          tts_model=SimpleNamespace(speaker_manager=manager)))
        benchmark.sync_speaker_managers(tts, "cuda")
        self.assertTrue(manager.use_cuda)
        manager.encoder.to.assert_called_once_with("cuda")
        benchmark.sync_speaker_managers(tts, "cpu")
        self.assertFalse(manager.use_cuda)
        benchmark.CoquiCloner("YourTTS", tts).clone("test", "ref.wav", "out.wav")
        tts.tts_to_file.assert_called_once_with(text="test", speaker_wav="ref.wav", file_path="out.wav", language="en")

    def test_clone_publication_is_atomic(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clone.wav"

            def broken(text, ref, partial):
                Path(partial).write_bytes(b"broken")
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                benchmark.clone_to_file(SimpleNamespace(clone=broken), "x", "ref", path)
            self.assertEqual(list(Path(temp).iterdir()), [])
            working = SimpleNamespace(clone=lambda t, r, p: sf.write(p, np.ones(256) * .1, 16000))
            benchmark.clone_to_file(working, "x", "ref", path)
            self.assertEqual(sf.info(path).frames, 256)

    def test_import_keeps_checkpoint_loading_policy(self):
        import subprocess
        import sys
        subprocess.run([sys.executable, "-B", "-c",
                        "import torch; original = torch.load; import audio_medusa.benchmark; assert torch.load is original"],
                       check=True)

    def test_benchmark_writes_real_tables_with_toy_models(self):
        class Verifier:
            def encode_batch(self, waveform):
                return torch.stack([waveform.mean(), waveform[:, ::5].mean(), waveform.square().mean()])[None]

        class CopyCloner:
            fail_once = True

            def tts_to_file(self, *, text, speaker_wav, file_path, language):
                if self.fail_once and "toy_" in Path(file_path).name:
                    self.fail_once = False
                    raise RuntimeError("Intentional synthesis failure in unit test")
                audio, rate = sf.read(speaker_wav, dtype="float32")
                sf.write(file_path, audio, rate, subtype="FLOAT")

        with tempfile.TemporaryDirectory() as tmp:
            input_dir = Path(tmp) / "input"
            input_dir.mkdir()
            output_dir = Path(tmp) / "run"
            chosen = {split: [str(i) for i in range(1, 40) if evaluation.split_of(str(i)) == split][:3]
                      for split in ("dev", "test")}
            t = np.arange(8192) / 16000
            for speaker in chosen["dev"] + chosen["test"]:
                for utterance in range(2):
                    waveform = .15 * np.sin(t * (900 + 10 * int(speaker) + utterance)) + .02 * (int(speaker) % 5)
                    if speaker == chosen["test"][0] and utterance == 0:
                        waveform = np.tile(waveform, 26)  # longer than the old 12s cap
                    sf.write(input_dir / f"{speaker}_{utterance}.wav", waveform, 16000, subtype="FLOAT")
                    (input_dir / f"{speaker}_{utterance}.txt").write_text("Reference transcript")
            config = {"model_type": "delta_only", "family": "delta_only",
                      "iterations": 2, "cosine_embed": 1, "snr_min": 20}
            args = SimpleNamespace(profile="smoke", seeds="42", texts=1, legacy=False,
                                   historical_grid=None, cloners=["YourTTS"], cloners_early=False,
                                   max_files=0, no_wer=True, utmos=False, robustness=False, listening_test=False,
                                   files=None, calibration_dir=None, heldout=["wavlm_sv"], controls=["Bandwidth_8k"],
                                   pesq_floor=None, resume=False, robust_speakers=6)
            copy_cloner = CopyCloner()
            with patch.multiple(benchmark, INPUT_DIR=str(input_dir), OUTPUT_DIR=str(output_dir), DEVICE="cpu"), \
                 patch.object(benchmark, "build_experiments", return_value=({"toy": config}, [])), \
                 patch.object(benchmark, "load_coqui", return_value={"YourTTS": copy_cloner}), \
                 patch.object(evaluation, "load_speechbrain_verifiers", return_value={"ecapa": Verifier(), "xvector": Verifier()}), \
                 patch.object(evaluation, "load_heldout_verifiers", return_value={"wavlm_sv": Verifier()}):
                with self.assertRaisesRegex(RuntimeError, "Incomplete experiment"):
                    benchmark.run(args)
                incomplete = json.loads((output_dir / "run_manifest.json").read_text())
                self.assertEqual(incomplete["status"], "incomplete")
                self.assertEqual(incomplete["coverage"]["expected"]["clone_rows"], 24)
                self.assertEqual(incomplete["coverage"]["observed"]["clone_rows"], 23)
                with self.assertRaisesRegex(ValueError, "completed"):
                    analyze(output_dir, Path(tmp) / "invalid-analysis", plots=False)
                args.resume = True
                benchmark.run(args)
            manifest = json.loads((output_dir / "run_manifest.json").read_text())
            self.assertEqual(manifest["calibration_speakers"], sorted(chosen["dev"]))
            self.assertEqual(manifest["successful_cloners"], {"YourTTS": 24})
            self.assertEqual(manifest["status"], "complete")
            stem = chosen["test"][0] + "_0"
            original = sf.info(input_dir / f"{stem}.wav")
            self.assertGreater(original.duration, 12)
            self.assertEqual(manifest["references"][stem]["samples"], original.frames)
            for f in output_dir.glob(f"*{stem}_*.wav"):
                self.assertEqual(sf.info(f).frames, original.frames)
            self.assertEqual((output_dir / "references" / (stem + ".txt")).read_text(), "Reference transcript")
            self.assertEqual(manifest["coverage"]["expected"], manifest["coverage"]["observed"])
            events = [json.loads(line) for line in (output_dir / "jobs.jsonl").read_text().splitlines()]
            self.assertEqual(sum(e["status"] == "failed" and e["stage"] == "synthesis" for e in events), 1)
            self.assertEqual(sum(e["status"] == "success" and e["stage"] == "synthesis" for e in events), 36)
            self.assertEqual(len(manifest["input_sha256"]), 12)
            self.assertTrue((output_dir / "clean_reference_quality.csv").is_file())
            self.assertTrue((output_dir / "summary_test_cloners-all.csv").is_file())

    def test_quality_matching_handles_unattainable_target_and_missing_metric(self):
        out, quality, strength = evaluation._bisect(lambda x: (None, x), 3, 0, 2, increasing=True)
        self.assertIsNone(out)
        self.assertEqual((quality, strength), (2, 2))
        with self.assertRaisesRegex(ValueError, "measurable PESQ"):
            evaluation._bisect(lambda x: (None, np.nan), 3, 0, 2, increasing=True)

    def test_reference_cap_rejects_oversized_without_cropping(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "1_0.wav"
            target = Path(tmp) / "canonical.wav"
            sf.write(reference, np.zeros(16000 * 31), 16000)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                references.canonicalize(reference, target)
            self.assertFalse(target.exists())
            with self.assertRaisesRegex(ValueError, "same|identical"):
                evaluation.audio_metrics(torch.zeros(1, 1000), torch.zeros(1, 900), "cpu", with_wer=False)

    def test_resume_requires_artifact_hash_and_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            state = RunState(output, {"code": "example"})
            path = output / "file"
            path.write_text("one")
            state.record("job", "synthesis", "success", path=path, dependency="source")
            with state.jobs_path.open("a") as f:
                f.write("{unfinished")
            with self.assertRaises(BlockingIOError):
                RunState(output, {"code": "example"}, resume=True)
            state.close()
            resumed = RunState(output, {"code": "example"}, resume=True)
            self.assertTrue(resumed.reusable("job", path, "source"))
            self.assertFalse(resumed.reusable("job", path, "different"))
            path.write_text("two")
            self.assertFalse(resumed.reusable("job", path, "source"))
            resumed.close()
            with self.assertRaisesRegex(ValueError, "identical"):
                RunState(output, {"code": "other"}, resume=True)

    def test_required_verifiers_cannot_be_replaced(self):
        with self.assertRaisesRegex(RuntimeError, "resemblyzer"):
            benchmark.require_models(["wavlm_sv", "resemblyzer"], {"wavlm_sv": object()}, "held-out verifiers")

    def test_baseline_rejection_and_new_rejection_are_distinct(self):
        result = evaluation.drop_metrics({"a": .2, "b": .2}, {"a": .3, "b": .8},
                                        {n: {"imp_mean": .1, "thr": .5} for n in ("a", "b")},
                                        {"heldout": ["a", "b"]})
        self.assertEqual(result["ASR_heldout"], 1)
        self.assertEqual(result["Baseline_Rejection_heldout"], .5)
        self.assertEqual(result["Baseline_Accepted_Count_heldout"], 1)
        self.assertEqual(result["New_Rejection_Given_Accepted_heldout"], 1)

    def test_independent_calibration_selector_excludes_cohort_and_incomplete_speakers(self):
        import importlib.util
        import io
        import tarfile
        spec = importlib.util.spec_from_file_location("prepare_calibration", ROOT / "scripts/prepare_calibration.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "dev-clean.tar.gz"
            def add_member(tar, name, payload):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            with tarfile.open(archive, "w:gz") as tar:
                for speaker, count in [("1089", 2), ("1", 1), ("2", 3), ("3", 2)]:
                    prefix = f"LibriSpeech/dev-clean/{speaker}/1"
                    trans = []
                    for i in reversed(range(count)):
                        uid = f"{speaker}-1-{i:04d}"
                        buf = io.BytesIO()
                        sf.write(buf, np.ones(48001) * .1, 16000, format="FLAC")
                        add_member(tar, f"{prefix}/{uid}.flac", buf.getvalue())
                        trans.append(f"{uid} TEST WORDS")
                    add_member(tar, f"{prefix}/{speaker}-1.trans.txt", "\n".join(trans).encode())
            output = Path(tmp) / "calib"
            module.prepare(archive, output, speakers=2, utterances=2)
            self.assertEqual({p.stem.split("-")[0] for p in output.glob("*.wav")}, {"2", "3"})
            self.assertEqual(len(list(output.glob("*.wav"))), 4)
            self.assertEqual({p.stem for p in output.glob("2-*.wav")}, {"2-1-0000", "2-1-0001"})

    def test_dataset_manifest_matches_speaker_split(self):
        manifest = json.loads((ARCHIVE / "run_manifest.json").read_text())
        with (ROOT / "data/benchmark_utterances.csv").open() as f:
            rows = list(csv.DictReader(f))
        speakers = [r["stem"].split("_")[0] for r in rows]
        self.assertEqual(len(rows), 60)
        self.assertEqual(set(speakers), set(manifest["splits"]))
        self.assertTrue(all(evaluation.split_of(s) == group for s, group in manifest["splits"].items()))


if __name__ == "__main__":
    unittest.main()
