"""Check the saved preflight and pilot scores without loading speech models."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_validation import MODES, validate


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def verify_raw_scores(directory):
    raw = pd.read_csv(directory / "verifier_scores.csv")
    clone = pd.read_csv(directory / "clone_individual.csv")
    gap = raw.CleanCloneCosine - raw.ImpostorMean
    raw["drop"] = ((raw.CleanCloneCosine - raw.ProtectedCloneCosine) /
                   gap.where(gap > 1e-4)).clip(-1, 1.5)
    raw["reject"] = (raw.ProtectedCloneCosine < raw.Threshold).astype(float)
    keys = ["Speaker", "File", "Seed", "Condition", "Cloner", "Text"]
    for group in ("seen", "heldout"):
        computed = raw[raw.Group == group].groupby(keys)[["drop", "reject"]].mean().reset_index()
        paired = clone.merge(computed, on=keys, validate="one_to_one")
        require(len(paired) == len(clone), f"Incomplete {group} verifier pairing")
        np.testing.assert_allclose(paired[f"Norm_Drop_{group}"], paired["drop"], atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(paired[f"ASR_{group}"], paired["reject"], atol=1e-12)
    return len(clone), len(raw)


def main():
    evidence = ROOT / "results/gpu"
    edits = load(evidence / "source_edits.json")
    lock = sha256(evidence / "cuda-preflight/requirements-gpu-tested.txt")
    for name, spec in MODES.items():
        directory = evidence / spec["directory"]
        receipt = load(directory / "gpu_validation_receipt.json")
        measured = validate(directory, spec)
        require(receipt["status"] == "passed", f"{name} did not finish")
        require(receipt["environment_sha256"] == lock, "Environment mismatch")
        for key in ("coverage", "model_identity"):
            require(measured[key] == receipt[key], f"{name} changed: {key}")

        # The two deployment helpers are specific to the original private run.
        for filename, expected in receipt["source_sha256"].items():
            if filename in {"scripts/monitor_kaggle.py", "scripts/prepare_kaggle_bundle.py"}:
                continue
            if filename in edits:
                # Only comments and docstrings differ in these four modules.
                require(edits[filename]["original"] == expected, f"Wrong run: {filename}")
                expected = edits[filename]["public"]
            require(sha256(ROOT / filename) == expected, f"Source mismatch: {filename}")

        clones, scores = verify_raw_scores(directory)
        print(f"{name}: {clones} syntheses, {scores} verifier scores")

    pilot = evidence / "development-pilot"
    quality = pd.read_csv(pilot / "protection_individual.csv")
    methods = quality[quality.Kind == "method"]
    require(len(methods) == 8 and methods.Nontrivial_Gate_Pass.all(), "Check quality gates")
    print(methods.groupby("Family")[["PESQ", "SNR_dB", "STOI"]].mean().round(4))


if __name__ == "__main__":
    main()
