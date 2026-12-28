"""Run the fixed development-only CUDA preflight or pilot and retain validation evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import distributions

import numpy as np
import pandas as pd

from audio_medusa.run_state import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[1]
MODES = json.loads((ROOT / "configs/gpu_validation.json").read_text())
GRID = ROOT / "configs/fresh_benchmark.json"
CLONERS = ["XTTS", "YourTTS"]
SEEN = ["ecapa", "xvector"]
HELDOUT = ["wavlm_sv", "resemblyzer"]
CONTROLS = ["Random_Phase", "Random_Smooth_Phase", "White_Noise", "Shaped_Noise", "MP3", "Bandwidth_8k"]


def environment():
    # Avoid an editable local-path entry in the portable requirements lock.
    packages = sorted((d.metadata["Name"].lower(), d.version) for d in distributions()
                      if d.metadata["Name"] and d.metadata["Name"].lower() != "audio-medusa")
    return "".join(f"{name}=={version}\n" for name, version in packages)


def code_identity():
    files = list((ROOT / "src/audio_medusa").glob("*.py"))
    files.extend((ROOT / "scripts").glob("*.py"))
    files.extend((ROOT / "tests").glob("*.py"))
    files.extend((ROOT / "configs").glob("*.json"))
    files.extend([ROOT / "configs/requirements-gpu-candidate.txt", ROOT / "pyproject.toml",
                  ROOT / "data/benchmark_utterances.csv", ROOT / "results/validation/local_cpu_manifest.json"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(spec, output):
    return [sys.executable, "-m", "audio_medusa.benchmark", "--device", "cuda",
            "--input", "data/benchmark", "--calibration-dir", "data/calibration",
            "--output", str(output), "--profile", spec["profile"], "--grid", str(GRID),
            "--files", *spec["files"], "--cloners", *CLONERS, "--heldout", *HELDOUT,
            "--controls", *CONTROLS, "--seeds", spec["seeds"], "--texts", str(spec["texts"])]


def read_json(path):
    return json.loads(path.read_text())


def validate(output, spec):
    m = read_json(output / "run_manifest.json")
    require(m["status"] == "complete" and m["device"] == "cuda", "CUDA benchmark incomplete")
    require(m["profile"] == spec["profile"] and set(m["reference_inputs"]) == set(spec["files"]),
            "Unexpected validation profile/cohort")
    require(set(m["splits"].values()) == {"dev"}, "Nondevelopment speaker used")
    require(m["coverage"]["expected"] == m["coverage"]["observed"], "Incomplete coverage")
    require(m["loaded_cloners"] == CLONERS and m["loaded_optimization_verifiers"] == SEEN
            and m["loaded_heldout_verifiers"] == HELDOUT, "Required model set was not loaded")
    require(m["control_families"] == CONTROLS and len(m["conditions"]) == 13 and m["ffmpeg"],
            "Missing control coverage")
    require(m["independent_calibration"] and not m["weak_calibration"], "Invalid calibration cohort")
    require(len(m["calibration_speakers"]) == 30 and set(m["calibration"]) == set(SEEN + HELDOUT),
            "Expected full independent calibration")
    require(max(r["duration_seconds"] for r in m["references"].values()) > 12, "Long reference missing")
    for info in m["references"].values():
        require(info["samples"] == round(info["duration_seconds"] * 16000)
                and abs(info["duration_seconds"] - info["source_duration_seconds"]) <= 1 / 16000,
                "Reference length mismatch")
        require(info["transcript_origin"] == "ground_truth", "Missing original transcript")
    identity = m["model_identity"]
    require(set(identity["verifier_checkpoints"]) == set(SEEN + HELDOUT)
            and all(identity["verifier_checkpoints"].values()), "Unverified verifier checkpoints")
    require(identity["verifier_checkpoints"]["resemblyzer"]["distribution_version"] == "0.1.4"
            and identity["verifier_checkpoints"]["resemblyzer"]["pretrained.pt"] ==
            "39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e",
            "Missing Resemblyzer checkpoint hash")
    require(set(identity["coqui_checkpoints"]) == set(CLONERS) and all(identity["coqui_checkpoints"].values()),
            "Missing Coqui checkpoints")
    for name, roles in (("XTTS", {"model", "config", "tokenizer", "speakers"}),
                        ("YourTTS", {"model", "config", "encoder", "encoder_config"})):
        recorded = identity["coqui_sources"][name]["roles"]
        require(roles <= set(recorded) and all(recorded[role] in identity["coqui_checkpoints"][name] for role in roles),
                f"Missing actual loaded checkpoint roles: {name}")
    require(set(identity["whisper_checkpoints"]) == {"tiny", "base"}, "Missing Whisper checkpoints")
    # Compare the actual GPU weight digests with the recorded release-1.1 CPU
    # checkpoint bytes. Modern Coqui may legitimately use a different release;
    # record changes explicitly and freeze the actual GPU identity for the pilot.
    old = read_json(ROOT / "results/validation/local_cpu_manifest.json")["model_identity"]["coqui_checkpoints"]
    cpu_comparison = {
        name: {file: {"cpu_sha256": digest, "gpu_sha256": identity["coqui_checkpoints"][name].get(file),
                      "match": identity["coqui_checkpoints"][name].get(file) == digest}
               for file, digest in files.items() if file.endswith((".pth", ".safetensors"))}
        for name, files in old.items()
    }
    train = pd.read_csv(output / "train_log.csv")
    controls = pd.read_csv(output / "control_log.csv")
    expected_controls = {(file, condition) for file in spec["files"]
                         for condition, meta in m["conditions"].items() if meta["kind"] == "control"}
    require(len(controls) == len(expected_controls) and
            set(controls[["file", "cond"]].itertuples(index=False, name=None)) == expected_controls,
            "Incomplete control jobs")
    require(np.isfinite(controls.pesq).all(), "Nonfinite control quality")
    quality = pd.read_csv(output / "protection_individual.csv")
    clean = pd.read_csv(output / "clean_reference_quality.csv")
    raw = pd.read_csv(output / "verifier_scores.csv")
    trial_keys = ["Speaker", "File", "Seed", "Condition", "Cloner", "Text", "Verifier"]
    require(not raw.duplicated(trial_keys).any(), "Duplicated verifier trials")
    expected = {(file, condition, cloner, text, verifier)
                for file in spec["files"] for condition in m["conditions"] for cloner in CLONERS
                for text in range(spec["texts"]) for verifier in SEEN + HELDOUT}
    actual = set(raw[["File", "Condition", "Cloner", "Text", "Verifier"]].itertuples(index=False, name=None))
    require(actual == expected and raw.Seed.eq(int(spec["seeds"])).all(), "Unexpected/missing verifier trials")
    require(set(raw.Verifier) == set(SEEN + HELDOUT) and len(raw) == 4 * m["expected_clone_rows"],
            "Missing per-verifier scores")
    require(np.isfinite(raw[["CleanCloneCosine", "ProtectedCloneCosine", "Threshold", "ImpostorMean"]]).all().all(),
            "Invalid raw verifier scores")
    require(np.isfinite(quality.WER).all() and np.isfinite(clean.WER).all(), "Missing WER")
    require(len(train) == len(spec["files"]) * len(spec["iterations"]), "Missing optimized references")
    for method, iterations in spec["iterations"].items():
        cfg = m["experiments"][method]
        require(cfg["iterations"] == iterations and cfg["snr_min"] == 20 and cfg["pesq_min"] == 3
                and cfg["hard_project"] and cfg["content_ce"] > 0 and cfg["content_preserve"] > 0,
                f"Unexpected {method} configuration")
        rows = train[train.cond.eq(method)]
        expected_whisper_steps = iterations // cfg["whisper_interval"] + 1
        require(len(rows) == len(spec["files"]) and rows.optimizer_updates.eq(iterations).all()
                and rows.skipped_steps.eq(0).all() and rows.whisper_steps.eq(expected_whisper_steps).all()
                and rows.whisper_ce_steps.eq(expected_whisper_steps).all() and rows.pesq_checks.gt(0).all(),
                f"Incomplete optimization/Whisper/quality gate path: {method}")
        require(np.isfinite(rows[["last_whisper_cos", "last_whisper_ce"]]).all().all(),
                f"Invalid Whisper loss: {method}")
        q = quality[quality.Condition.eq(method)]
        require(q.loc[q.Nontrivial.eq(True), "Quality_Gate_Pass"].eq(True).all(),
                f"Nontrivial output fails quality gate: {method}")
    require((output / "analysis/paired_effects_by_verifier.csv").is_file()
            and (output / "analysis/perturbation_outcomes.csv").is_file(), "Missing analysis tables")
    comparisons = pd.read_csv(output / "analysis/paired_effects.csv")
    require("additive_vs_source_filter" in set(comparisons.comparison), "Missing paired method comparison")
    require(m["overall_cuda_memory"]["peak_allocated_bytes"] > 0, "Missing CUDA allocation measurement")
    events = [json.loads(line) for line in (output / "jobs.jsonl").read_text().splitlines()]
    timing = {}
    for stage in ("calibration", "protection", "synthesis", "evaluation"):
        latest = {r["job"]: r for r in events if r["stage"] == stage}
        require(all(r["status"] == "success" for r in latest.values()), f"Unresolved {stage} job")
        timing[stage] = {"jobs": len(latest), "seconds": sum(r["info"].get("secs", 0) for r in latest.values())}
    return {"coverage": m["coverage"], "model_identity": identity, "cpu_coqui_weight_comparison": cpu_comparison,
            "job_timing": timing,
            "method_timing": train.groupby("cond").secs.agg(["count", "mean", "max"]).to_dict("index"),
            "method_peak_cuda_bytes": train.groupby("cond").peak_allocated_bytes.max().to_dict(),
            "overall_cuda_memory": m["overall_cuda_memory"], "runtime": m["runtime"],
            "selection_counts": {name: dict(Counter(group.selected)) for name, group in train.groupby("cond")},
            "nontrivial_quality_pass_counts": train.groupby("cond").nontrivial_gate_pass.sum().to_dict()}


def execute(mode, provisioned_identity=None):
    spec = MODES[mode]
    output = ROOT / "runs" / spec["directory"]
    preflight = ROOT / "runs/cuda-preflight"
    lock = preflight / "requirements-gpu-tested.txt"
    receipt = preflight / "gpu_validation_receipt.json"
    env = environment()
    source = code_identity()
    if mode == "DEVELOPMENT_PILOT":
        require(receipt.is_file() and lock.is_file(), "Complete successful CUDA_PREFLIGHT first")
        previous = read_json(receipt)
        require(previous["status"] == "passed" and previous["source_sha256"] == source
                and lock.read_text() == env and previous["environment_sha256"] == sha256(lock),
                "Source or tested GPU environment changed; repeat preflight in a new run directory")
    completed_receipt = output / "gpu_validation_receipt.json"
    if completed_receipt.is_file():
        measured = read_json(completed_receipt)
        require(measured["status"] == "passed" and measured["source_sha256"] == source
                and lock.is_file() and lock.read_text() == env
                and measured["environment_sha256"] == sha256(lock),
                "Previously validated run no longer matches this source/environment")
        validate(output, spec)
        print(json.dumps(measured, indent=2))
        return
    start = time.perf_counter()
    args = command(spec, output)
    if mode == "CUDA_PREFLIGHT" and provisioned_identity:
        args.extend(["--expected-model-identity", str(provisioned_identity)])
    if mode == "DEVELOPMENT_PILOT":
        args.extend(["--expected-model-identity", str(preflight / "model_identity.json")])
    resumed_incomplete = output.exists()
    subprocess.run(args + (["--resume"] if resumed_incomplete else []), cwd=ROOT, check=True)
    measured = validate(output, spec)
    first_manifest = read_json(output / "run_manifest.json")
    duration = time.perf_counter() - start
    if mode == "CUDA_PREFLIGHT":
        ledger = output / "jobs.jsonl"
        before = sha256(ledger)
        start = time.perf_counter()
        subprocess.run(args + ["--resume"], cwd=ROOT, check=True)
        verified = validate(output, spec)
        require(sha256(ledger) == before, "Resume recomputed or appended jobs")
        require(measured["model_identity"] == verified["model_identity"], "Model identity changed on resume")
        measured["resume_wall_seconds"] = time.perf_counter() - start
        measured["resume_ledger_sha256"] = before
        atomic_json(output / "initial_completed_manifest.json", first_manifest)
    else:
        require(measured["model_identity"] == previous["model_identity"],
                "Pilot model checkpoint identities differ from preflight")
    require(environment() == env and code_identity() == source, "Environment or source changed during validation")
    if mode == "CUDA_PREFLIGHT":
        lock.write_text(env)
    result = {"status": "passed", "mode": mode, "source_sha256": source,
              "environment_sha256": sha256(lock), "wall_seconds": duration, "resumed_existing_run": resumed_incomplete, **measured}
    atomic_json(output / "gpu_validation_receipt.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--provisioned-identity", type=Path)
    args = parser.parse_args()
    execute(args.mode, args.provisioned_identity)
