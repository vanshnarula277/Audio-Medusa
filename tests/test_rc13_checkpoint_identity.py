"""Regression fixtures matching modern HF snapshots and legacy Coqui load receipts."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from audio_medusa.checkpoints import coqui_checkpoint_identity


class Checkpoints(unittest.TestCase):
    def test_hf_snapshot_symlinks_hash_actual_loaded_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "hub/models--tts-hub--XTTS-v2/snapshots/0123456789abcdef"
            blobs = snapshot.parent.parent / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            expected = {}
            for filename in ("model.pth", "config.json", "vocab.json", "speakers_xtts.pth"):
                blob = blobs / filename.replace(".", "-")
                blob.write_bytes(filename.encode())
                (snapshot / filename).symlink_to(blob)
                expected[filename] = hashlib.sha256(filename.encode()).hexdigest()
            empty_cache = root / "tts_models--multilingual--multi-dataset--xtts_v2"
            empty_cache.mkdir()
            model = SimpleNamespace(manager=SimpleNamespace(output_prefix=root),
                                    synthesizer=SimpleNamespace(tts_checkpoint=snapshot / "model.pth",
                                                                tts_config_path=snapshot / "config.json"))
            hashes, source = coqui_checkpoint_identity("XTTS", model)
            self.assertEqual(hashes, expected)
            self.assertEqual(source["snapshot_revision"], "0123456789abcdef")
            self.assertEqual(source["roles"]["model"], "model.pth")
            (snapshot / "model.pth").unlink()
            with self.assertRaisesRegex(RuntimeError, "model file missing"):
                coqui_checkpoint_identity("XTTS", model)

    def test_legacy_xtts_directory_receipt_and_missing_config(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in ("model.pth", "config.json", "vocab.json", "speakers_xtts.pth"):
                (root / filename).write_text(filename)
            model = SimpleNamespace(synthesizer=SimpleNamespace(tts_checkpoint="", tts_config_path=""),
                                    _medusa_download_receipt=(None, None, None, None, root))
            hashes, source = coqui_checkpoint_identity("XTTS", model)
            self.assertEqual(set(hashes), {"model.pth", "config.json", "vocab.json", "speakers_xtts.pth"})
            self.assertIsNone(source["snapshot_revision"])
            (root / "config.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "config file missing"):
                coqui_checkpoint_identity("XTTS", model)

    def test_yourtts_external_encoder_and_speaker_files_are_hashed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model_dir = root / "model"
            encoder_dir = root / "encoder"
            model_dir.mkdir()
            encoder_dir.mkdir()
            files = [model_dir / "model_file.pth", model_dir / "config.json",
                     encoder_dir / "model_se.pth", encoder_dir / "config_se.json",
                     encoder_dir / "speakers.json"]
            for path in files:
                path.write_text(path.name)
            args = SimpleNamespace(d_vector_file=[str(files[-1])])
            synth = SimpleNamespace(tts_checkpoint=files[0], tts_config_path=files[1],
                                    encoder_checkpoint=files[2], encoder_config=files[3],
                                    tts_model=SimpleNamespace(config=SimpleNamespace(model_args=args)))
            model = SimpleNamespace(synthesizer=synth)
            hashes, roles = coqui_checkpoint_identity("YourTTS", model)
            self.assertEqual(set(hashes), {p.name for p in files})
            self.assertEqual(roles["roles"]["encoder"], "model_se.pth")
            files[2].unlink()
            with self.assertRaisesRegex(RuntimeError, "encoder file missing"):
                coqui_checkpoint_identity("YourTTS", model)

    def test_no_guess_from_arbitrary_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.pth").write_bytes(b"unrelated")
            model = SimpleNamespace(synthesizer=SimpleNamespace(), manager=SimpleNamespace(output_prefix=root))
            with self.assertRaisesRegex(RuntimeError, "no checkpoint path"):
                coqui_checkpoint_identity("XTTS", model)


if __name__ == "__main__":
    unittest.main()
