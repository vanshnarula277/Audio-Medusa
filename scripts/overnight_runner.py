"""Kaggle stage orchestration. Import only after release manifest verification."""
import contextlib
import csv
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


class Overnight:
    def __init__(self, work, evidence, license_accepted, pilot_approved):
        if not license_accepted:
            raise RuntimeError("Explicit user model-license acceptance is required")
        self.work = Path(work)
        self.evidence = Path(evidence)
        self.evidence.mkdir(parents=True, exist_ok=False)
        self.venv = self.work.parent / "venv"
        self.python = self.venv / "bin/python"
        self.pilot_approved = pilot_approved
        self.state = {"status": "running", "stages": {}, "pilot_approved": pilot_approved,
                      "license_acceptance_confirmed": license_accepted, "full_benchmark_approved": False}
        # Use the platform runtime paths/devices, without inspecting or copying
        # authentication or unrelated environment variables.
        inherited = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM",
                     "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME",
                     "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
                     "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "TMPDIR", "TZ")
        self.env = {key: os.environ[key] for key in inherited if key in os.environ}
        self.env.setdefault("PATH", os.defpath)
        self.env.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                        PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MEDUSA_DEV_FRAC="0.3",
                        MEDUSA_WER_MODEL="base", MEDUSA_F5="0",
                        PIP_CONFIG_FILE=os.devnull, PIP_INDEX_URL="https://pypi.org/simple",
                        COQUI_TOS_AGREED="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                        PIP_DEFAULT_TIMEOUT="180", PIP_RETRIES="3", UV_HTTP_TIMEOUT="180")
        for key, name in (("HF_HOME", "hf"), ("TTS_HOME", "tts"), ("XDG_CACHE_HOME", "xdg"),
                          ("MPLCONFIGDIR", "mpl"), ("UV_PYTHON_INSTALL_DIR", "python"),
                          ("UV_CACHE_DIR", "uv-cache"), ("PIP_CACHE_DIR", "pip-cache")):
            folder = self.work.parent / name
            folder.mkdir(exist_ok=True)
            self.env[key] = str(folder)
        self.save_state()

    def save_state(self):
        write_json(self.evidence / "overnight_status.json", self.state)

    def collect(self):
        """Copy only small numerical evidence, never audio or model artifacts."""
        for mode in ("provisioning", "cuda-preflight", "development-pilot"):
            source = self.work / "runs" / mode
            if not source.is_dir():
                continue
            candidates = list(source.glob("*")) + list((source / "analysis").rglob("*.csv"))
            for file in candidates:
                if not file.is_file() or file.suffix not in {".json", ".jsonl", ".csv", ".txt"}:
                    continue
                if file.stat().st_size > 20 * 1024 * 1024:
                    continue
                destination = self.evidence / mode / file.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                shutil.copyfile(file, temporary)
                temporary.replace(destination)
        data = self.work / "data/overnight_data_identity.json"
        if data.is_file():
            shutil.copyfile(data, self.evidence / data.name)

    @contextlib.contextmanager
    def stage(self, name):
        started = time.monotonic()
        self.state["current_stage"] = name
        self.state["stages"][name] = {"status": "running"}
        self.save_state()
        print(f"[{name}] starting", flush=True)
        try:
            yield
        except BaseException:
            error = traceback.format_exc()
            (self.evidence / "failure_traceback.txt").write_text(error)
            self.state["stages"][name] = {"status": "failed", "seconds": time.monotonic() - started}
            self.state["status"] = "failed"
            self.save_state()
            try:
                self.collect()
                self.report()
            except Exception:
                (self.evidence / "export_failure.txt").write_text(traceback.format_exc())
            print(error, flush=True)
            raise
        else:
            self.state["stages"][name] = {"status": "passed", "seconds": time.monotonic() - started}
            self.save_state()
            self.collect()
            self.report()
            print(f"[{name}] passed", flush=True)

    def run(self, label, *command):
        log = self.evidence / f"{label}.log"
        with log.open("w") as out:
            process = subprocess.Popen([str(a) for a in command], cwd=self.work, env=self.env,
                                       stdout=out, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        code = process.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        self.collect()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        self.collect()
        if code != 0:
            tail = log.read_text(errors="replace").splitlines()[-100:]
            print("\n".join(tail), flush=True)
            raise RuntimeError(f"{label} exited with code {code}; complete output is in {log.name}")
        print(f"  {label}: exit 0", flush=True)

    def environment(self):
        with self.stage("A_environment"):
            uv = shutil.which("uv")
            if not uv:
                tools = self.work.parent / "bootstrap-tools"
                self.run("bootstrap-uv", sys.executable, "-m", "pip", "install", "--target", tools, "uv==0.14.0")
                uv = str(tools / "bin/uv")
            self.run("uv-version", uv, "--version")
            self.run("python-install", uv, "--no-config", "python", "install", "3.11")
            self.run("venv-create", uv, "--no-config", "venv", "--seed", "--managed-python", "--python", "3.11", self.venv)
            self.env["PATH"] = str(self.venv / "bin") + os.pathsep + self.env["PATH"]
            self.run("python-pip", self.python, "-m", "pip", "--version")
            self.run("python-version", self.python, "-c",
                     "import sys; assert sys.version_info[:2] == (3,11); assert sys.prefix != sys.base_prefix; print(sys.version)")
            pip = [self.python, "-m", "pip", "install", "--disable-pip-version-check"]
            self.run("build-dependencies", *pip, "setuptools==80.9.0", "wheel", "numpy==1.26.4", "Cython", "six==1.17.0")
            self.run("torch-install", *pip, "torch==2.8.0", "torchaudio==2.8.0",
                     "--index-url", "https://download.pytorch.org/whl/cu126")
            self.run("pesq-install", *pip, "--no-build-isolation", "pesq==0.0.4")
            self.run("dependencies", *pip, "-e", str(self.work) + "[audio,cloning]",
                     "-c", "configs/requirements-gpu-candidate.txt", "--report", self.evidence / "pip-install-report.json")
            ffmpeg = shutil.which("ffmpeg", path=self.env["PATH"])
            if ffmpeg:
                self.run("system-ffmpeg-encoders", ffmpeg, "-hide_banner", "-encoders")
            if not ffmpeg or "libmp3lame" not in (self.evidence / "system-ffmpeg-encoders.log").read_text():
                self.run("ffmpeg-install", *pip, "imageio-ffmpeg==0.6.0")
                self.run("ffmpeg-link", self.python, "-c",
                         "import imageio_ffmpeg, pathlib, sys; pathlib.Path(sys.prefix, 'bin', 'ffmpeg').symlink_to(imageio_ffmpeg.get_ffmpeg_exe())")
            self.run("ffmpeg-version", "ffmpeg", "-version")
            self.run("ffmpeg-encoders", "ffmpeg", "-hide_banner", "-encoders")
            if "libmp3lame" not in (self.evidence / "ffmpeg-encoders.log").read_text():
                raise RuntimeError("FFmpeg has no libmp3lame encoder")
            self.run("pip-check", self.python, "-m", "pip", "check")
            self.run("gpu-hardware", "nvidia-smi")
            self.run("actual-cuda-imports", self.python, "-c",
                     "import torch,torchaudio,six,matplotlib,librosa,soundfile,pesq,pystoi,whisper,speechbrain,resemblyzer,transformers; "
                     "from TTS.api import TTS; from transformers import WavLMForXVector; "
                     "assert torch.cuda.is_available() and torch.version.cuda=='12.6'; "
                     "x=torch.ones((16,16),device='cuda',requires_grad=True); (x@x).sum().backward(); "
                     "assert x.grad.is_cuda and torch.isfinite(x.grad).all(); torch.cuda.synchronize(); "
                     "assert matplotlib.get_backend().lower()=='agg'; "
                     "print(torch.__version__,torchaudio.__version__,torch.cuda.get_device_name(0))")
            self.run("unit-tests", self.python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v")

    def data(self):
        with self.stage("B_data"):
            self.run("prepare-data", self.python, "-B", "scripts/prepare_overnight_data.py")

    def provision(self):
        with self.stage("C_provisioning"):
            self.run("model-provisioning", self.python, "-B", "scripts/provision_models.py",
                     "--output", "runs/provisioning", "--device", "cuda")
            receipt = json.loads((self.work / "runs/provisioning/provisioning_receipt.json").read_text())
            if receipt["status"] != "passed":
                raise RuntimeError("Model provisioning did not pass")

    def freeze(self):
        with self.stage("D_environment_freeze"):
            self.run("resolved-environment", self.python, "-m", "pip", "freeze", "--all")
            # Record installed distributions and execution source before optimization.
            self.run("environment-identity", self.python, "-c",
                     "import sys,json,platform,torch; sys.path.insert(0,'scripts'); "
                     "from gpu_validation import code_identity,environment; "
                     "from pathlib import Path; "
                     "Path(sys.argv[1]).write_text(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,"
                     "cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),gpu_count=torch.cuda.device_count(),gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,"
                     "source_sha256=code_identity(),environment=environment()),indent=2))",
                     self.evidence / "environment_before_run.json")

    def preflight(self):
        with self.stage("E_cuda_preflight"):
            self.run("cuda-preflight", self.python, "-B", "scripts/gpu_validation.py", "CUDA_PREFLIGHT",
                     "--provisioned-identity", "runs/provisioning/model_identity.json")
            before = json.loads((self.evidence / "environment_before_run.json").read_text())
            lock = self.work / "runs/cuda-preflight/requirements-gpu-tested.txt"
            receipt = json.loads((self.work / "runs/cuda-preflight/gpu_validation_receipt.json").read_text())
            if lock.read_text() != before["environment"] or receipt["source_sha256"] != before["source_sha256"]:
                raise RuntimeError("Resolved environment/source changed after the freeze")
            if receipt["status"] != "passed":
                raise RuntimeError("CUDA preflight did not pass")

    def pilot(self):
        if not self.pilot_approved:
            self.state["stages"]["F_development_pilot"] = {"status": "not_approved"}
            self.save_state()
            return
        with self.stage("F_development_pilot"):
            if self.state["stages"].get("E_cuda_preflight", {}).get("status") != "passed":
                raise RuntimeError("Preflight must pass before development pilot")
            self.run("development-pilot", self.python, "-B", "scripts/gpu_validation.py", "DEVELOPMENT_PILOT")

    def finish(self):
        with self.stage("G_export"):
            self.collect()
            self.state["status"] = "complete"
        self.save_state()
        self.report()

    def report(self):
        lines = ["# Audio Medusa overnight GPU validation", "", f"Status **{self.state['status']}**.", "",
                 "This run uses development inputs for engineering validation and runtime measurement. Full research benchmark disabled.", "",
                 "| Stage | Status | Seconds |", "|---|---|---:|"]
        for name, entry in self.state["stages"].items():
            seconds = entry.get("seconds")
            lines.append(f"| {name} | {entry['status']} | {seconds:.1f} |" if seconds is not None else f"| {name} | {entry['status']} | — |")
        tests = self.evidence / "unit-tests.log"
        if tests.is_file():
            text = tests.read_text(errors="replace")
            match = re.search(r"Ran (\d+) tests in ([\d.]+)s", text)
            if match:
                lines.extend(["", f"Automated tests: {match.group(1)} in {match.group(2)} seconds; "
                              f"{'passed' if self.state['stages'].get('A_environment', {}).get('status') == 'passed' else 'see complete test log'}."])
        for mode in ("provisioning", "cuda-preflight", "development-pilot"):
            directory = self.evidence / mode
            receipt = directory / ("provisioning_receipt.json" if mode == "provisioning" else "gpu_validation_receipt.json")
            if not receipt.is_file():
                continue
            data = json.loads(receipt.read_text())
            lines.extend(["", f"## {mode}", "", f"Status **{data['status']}**.", "", "See the corresponding JSON receipt for actual checkpoint hashes, device and numerical checks."])
            if mode == "provisioning":
                lines.append(f"Provisioned {len(data.get('references',{}))} complete references.")
                continue
            lines.extend(["", f"- Wall seconds: {data['wall_seconds']:.2f}", f"- Coverage: {data['coverage']}",
                          f"- Peak CUDA memory bytes: {data['overall_cuda_memory']}",
                          f"- Per-method timing: {data['method_timing']}",
                          f"- Identity and checkpoint selection: {data['selection_counts']}",
                          f"- Nontrivial quality-pass counts: {data['nontrivial_quality_pass_counts']}"])
            if "resume_ledger_sha256" in data:
                lines.append(f"- Resume verified unchanged ledger SHA-256: {data['resume_ledger_sha256']}")
            lines.extend(["", "Quality metrics, per-cloner and per-verifier summaries, comparisons, and identity outcomes are in this mode's CSV evidence."])
            qfile = directory / "protection_individual.csv"
            if qfile.is_file():
                rows = list(csv.DictReader(qfile.open()))
                for method in ("DELTA_e100_snr20", "SF_snr20"):
                    selected = [r for r in rows if r["Condition"] == method]
                    if selected:
                        averages = {k: sum(float(r[k]) for r in selected)/len(selected) for k in ("PESQ","SNR_dB","STOI","WER")}
                        lines.append(f"- {method}: {averages}")
            if mode == "development-pilot":
                # Scale actual measured jobs. Extrapolation is approximate;
                # longer test references and device variability remain unknown.
                jobs = data["job_timing"]
                optimize = sum(v["mean"] * 180 for v in data["method_timing"].values())
                control = max(0, jobs["protection"]["seconds"] - sum(v["mean"] * v["count"] for v in data["method_timing"].values()))
                control *= 180 / 4
                synthesis = jobs["synthesis"]["seconds"] * 9600 / 224
                evaluation = jobs["evaluation"]["seconds"] * 9360 / 208
                estimate = (optimize + control + synthesis + evaluation + jobs["calibration"]["seconds"]) / 3600
                lines.append(f"- Estimated full experiment duration by stage scaling: {estimate:.2f} GPU hours (planning estimate only).")
            outcomes = directory / "analysis/perturbation_outcomes.csv"
            if outcomes.is_file():
                lines.extend(["", "| Method | Trials | Identity fallback rate | Identity selected rate | Nontrivial quality-pass rate |",
                              "|---|---:|---:|---:|---:|"])
                for row in csv.DictReader(outcomes.open()):
                    if row["split"] == "dev":
                        lines.append(f"| {row['Condition']} | {row['n_trials']} | {float(row['identity_fallback_mean']):.1%} | {float(row['identity_selected_mean']):.1%} | {float(row['nontrivial_quality_pass_mean']):.1%} |")
            summary = directory / "analysis/summary_by_verifier.csv"
            if summary.is_file():
                lines.extend(["", "| Cloner | Verifier | Method | Mean normalized drop | Speakers |",
                              "|---|---|---|---:|---:|"])
                for row in csv.DictReader(summary.open()):
                    if row["split"] == "dev" and row["metric"] == "Norm_Drop" and row["Condition"] in ("DELTA_e100_snr20", "SF_snr20"):
                        lines.append(f"| {row['Cloner']} | {row['Verifier']} | {row['Condition']} | {row['mean'] or 'undefined'} | {row['n_speakers']} |")
            pairs = directory / "analysis/paired_effects.csv"
            if pairs.is_file():
                lines.extend(["", "| Cloner scope | Paired additive minus SF subset | Mean drop difference | 95% CI | Speakers |",
                              "|---|---|---:|---|---:|"])
                for row in csv.DictReader(pairs.open()):
                    if row.get("comparison") == "additive_vs_source_filter" and row["split"] == "dev" and row["metric"] == "Norm_Drop_heldout" and row["subset"] in ("all_pairs", "both_quality_gates", "both_nontrivial_and_quality_gated"):
                        lines.append(f"| {row['cloner_scope']} | {row['subset']} | {row['mean_diff'] or 'undefined'} | [{row['ci_lo']}, {row['ci_hi']}] | {row['n_speakers']} |")
        if self.state["status"] == "failed":
            lines.extend(["", "## Failure", "", "See failure_traceback.txt and the failed stage's complete log. Available numerical artifacts were retained."])
        lines.extend(["", "## Limitations", "", "Independent corrected full-cohort efficacy, test-speaker generalization, and any broader voice-cloner transfer remain unmeasured. Small development-set statistics are descriptive. No human listening study was performed.", ""])
        (self.evidence / "OVERNIGHT_REPORT.md").write_text("\n".join(lines))
