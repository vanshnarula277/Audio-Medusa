"""Test Kaggle extracted/ZIP layouts, tampering, guard and report logic."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_script("bundle_integrity")
        self.files = {"pyproject.toml": b"test", "scripts/overnight_runner.py": b"example"}
        self.raw = json.dumps({"files": {k: hashlib.sha256(v).hexdigest() for k,v in self.files.items()}}).encode()
        self.digest = hashlib.sha256(self.raw).hexdigest()

    def test_extracted_nested_layout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "input/datasets/owner/project/nested"
            src.mkdir(parents=True)
            (src / self.bundle.MANIFEST).write_bytes(self.raw)
            for k,v in self.files.items():
                target = src / k
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(v)
            self.assertEqual(self.bundle.materialize(root / "input", root / "work", self.digest), 2)
            self.assertEqual((root / "work/scripts/overnight_runner.py").read_bytes(), b"example")

    def test_zip_layout_and_tamper(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input"
            source.mkdir()
            archive = source / self.bundle.ZIP_NAME
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("project/" + self.bundle.MANIFEST, self.raw)
                for k,v in self.files.items():
                    z.writestr("project/" + k, v)
            self.assertEqual(self.bundle.materialize(source, root / "work", self.digest), 2)
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(self.bundle.MANIFEST, self.raw)
                for k,v in self.files.items():
                    z.writestr(k, b"tampered" if k.endswith(".py") else v)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                self.bundle.materialize(source, root / "bad", self.digest)
            self.assertFalse((root / "bad").exists())

    def test_path_traversal_rejected(self):
        for name in ("../escape", "/absolute", "dir/../../escape"):
            with self.assertRaises(ValueError):
                self.bundle.safe_relative(name)

    def test_license_guard_before_environment_changes(self):
        runner = load_script("overnight_runner")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "license"):
                runner.Overnight(root / "work", root / "evidence", False, True)
            self.assertFalse((root / "evidence").exists())

    def test_failed_stage_retains_root_traceback(self):
        runner = load_script("overnight_runner")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            r = runner.Overnight(work, root / "evidence", True, False)
            with self.assertRaisesRegex(ValueError, "synthetic test failure"):
                with r.stage("A_test"):
                    raise ValueError("synthetic test failure")
            self.assertIn("synthetic test failure", (root / "evidence/failure_traceback.txt").read_text())
            self.assertEqual(json.loads((root / "evidence/overnight_status.json").read_text())["status"], "failed")
            self.assertTrue((root / "evidence/OVERNIGHT_REPORT.md").is_file())


if __name__ == "__main__":
    unittest.main()
