"""Exercise the CUDA receipt schema using the real CPU wiring artifact plus MOCK GPU metadata.

This is a unit regression for the validator/JSON writer. It is not a GPU measurement.
"""
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from audio_medusa.run_state import atomic_json

ROOT = Path(__file__).resolve().parents[1]


class ReceiptSchema(unittest.TestCase):
    def test_validator_receipt_can_be_serialized(self):
        spec = importlib.util.spec_from_file_location("gpu_validation", ROOT / "scripts/gpu_validation.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "fixture"
            shutil.copytree(ROOT / "results/validation/rc13_cpu_all", run)
            # Synthetic GPU-only metadata. Real archived CPU scores are never modified.
            manifest = json.loads((run / "run_manifest.json").read_text())
            manifest.update(device="cuda", profile="cuda_preflight", weak_calibration=False,
                            calibration_speakers=[str(i) for i in range(30)],
                            overall_cuda_memory={"peak_allocated_bytes": 1, "peak_reserved_bytes": 2})
            (run / "run_manifest.json").write_text(json.dumps(manifest))
            train = pd.read_csv(run / "train_log.csv")
            train["peak_allocated_bytes"] = 1
            train.to_csv(run / "train_log.csv", index=False)
            result = module.validate(run, module.MODES["CUDA_PREFLIGHT"])
            self.assertEqual(result["selection_counts"]["DELTA_e100_snr20"], {"identity_selected": 2})
            self.assertEqual(result["selection_counts"]["SF_snr20"], {"gated": 2})
            self.assertEqual(result["coverage"]["observed"]["clone_rows"], 52)
            target = run / "MOCK_receipt.json"
            atomic_json(target, result)
            self.assertEqual(json.loads(target.read_text())["selection_counts"], result["selection_counts"])


if __name__ == "__main__":
    unittest.main()
