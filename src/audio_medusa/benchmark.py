"""Run optimization, synthesis and speaker verification on a fixed speech cohort."""

import os
import sys
import platform
import json
import time
import gc
import glob
import hashlib
import shlex
import argparse
import subprocess
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.transforms as T

from . import evaluation as ev
from .checkpoints import coqui_checkpoint_identity
import traceback
from .references import MAX_DURATION_SEC, canonicalize, inspect_reference, save_reference, validate_reference_output
from .run_state import RunState, atomic_json, sha256
from .training import (build_experiments, train_one, cfg_hash, prepare_whisper_targets, pesq_wb, snr_db,
                         initialize_optimizer_runtime,
                         CODE_VERSION)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000
INPUT_DIR = "./data/benchmark"
OUTPUT_DIR = "./runs/benchmark"
DEV_FRAC = float(os.environ.get("MEDUSA_DEV_FRAC", "0.3"))
WER_MODEL = os.environ.get("MEDUSA_WER_MODEL", "base")
CLONE_TEXTS = [
    "This is a voice cloning test to evaluate the protection quality of the audio defense system.",
    "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "Please confirm that the meeting has been moved to Thursday afternoon at three.",
]


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synthesis_seed(seed, stem, cloner, prompt):
    key = json.dumps([seed, stem, cloner, prompt], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def package_versions():
    found = {}
    for name in ("torch", "torchaudio", "speechbrain", "TTS", "coqui-tts", "transformers",
                 "openai-whisper", "numpy", "scipy", "pandas", "soundfile", "pesq", "pystoi",
                 "librosa", "resemblyzer", "huggingface-hub", "safetensors", "numba", "matplotlib"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


# dataset preparation (LibriSpeech test-clean, with ground-truth transcripts)
def resolve_device(choice):
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    return choice


def sync_speaker_managers(tts, device):
    synth = getattr(tts, "synthesizer", None)
    if synth is not None and hasattr(synth, "use_cuda"):
        synth.use_cuda = device.startswith("cuda")
    seen = set()
    for owner in (tts, synth, getattr(synth, "tts_model", None), getattr(tts, "tts_model", None)):
        manager = getattr(owner, "speaker_manager", None)
        if manager is None or id(manager) in seen:
            continue
        seen.add(id(manager))
        manager.use_cuda = device.startswith("cuda")
        encoder = getattr(manager, "encoder", None)
        if encoder is not None:
            encoder.to(device)


class CoquiCloner:
    heldout = False

    def __init__(self, name, tts):
        self.name, self.tts = name, tts

    def clone(self, text, ref, out):
        options = {"text": text, "speaker_wav": ref, "file_path": out}
        if getattr(self.tts, "is_multi_lingual", True):
            options["language"] = "en"
        self.tts.tts_to_file(**options)


class F5Cloner:
    """Held-out cloner (pip install f5-tts). Signature checked against the public F5TTS API; adjust if yours differs."""
    name, heldout = "F5TTS", True

    def __init__(self):
        from f5_tts.api import F5TTS
        self.m = F5TTS()

    def clone(self, text, ref, out):
        self.m.infer(ref_file=ref, ref_text="", gen_text=text, file_wave=out)


class CommandCloner:
    """Plug in OpenVoice / CosyVoice / anything: MEDUSA_EXTRA_CLONER_CMD='python my.py --ref {ref} --text {text} --out {out}'."""
    heldout = True

    def __init__(self, name, template):
        self.name, self.template = name, template

    def clone(self, text, ref, out):
        command = [arg.format(ref=ref, text=text, out=out) for arg in shlex.split(self.template)]
        subprocess.run(command, check=True)


COQUI_MODELS = {
    "XTTS": "tts_models/multilingual/multi-dataset/xtts_v2",
    "YourTTS": "tts_models/multilingual/multi-dataset/your_tts",
}


def load_coqui(names):
    from TTS.api import TTS

    class TrackedTTS(TTS):
        def download_model_by_name(self, *args, **kwargs):
            result = super().download_model_by_name(*args, **kwargs)
            self._medusa_download_receipt = result
            return result

    models = {}
    for name in names:
        try:
            scope = nullcontext()
            if name == "XTTS":
                from TTS.config.shared_configs import BaseDatasetConfig
                from TTS.tts.configs.xtts_config import XttsConfig
                from TTS.tts.models.xtts import XttsArgs, XttsAudioConfig
                scope = torch.serialization.safe_globals([BaseDatasetConfig, XttsConfig, XttsArgs, XttsAudioConfig])
            with scope:
                instance = TrackedTTS(model_name=COQUI_MODELS[name]).to(DEVICE)
            sync_speaker_managers(instance, DEVICE)
            if DEVICE == "cuda" and any(p.device.type != "cuda" for p in instance.synthesizer.tts_model.parameters()):
                raise RuntimeError(f"{name} TTS weights are not all on CUDA")
            if name == "XTTS":
                synth = instance.synthesizer
                for cfg in (synth.tts_config, synth.tts_model.config):
                    cfg.max_ref_len = MAX_DURATION_SEC
                    cfg.gpt_cond_len = MAX_DURATION_SEC
                    cfg.sound_norm_refs = False
            instance._medusa_checkpoint_hashes, instance._medusa_checkpoint_source = coqui_checkpoint_identity(name, instance)
            models[name] = instance
        except Exception as exc:
            print(f"   {name} model unavailable: {exc}", file=sys.stderr)
            traceback.print_exc()
    return models


def load_heldout_cloners():
    out = []
    if os.environ.get("MEDUSA_F5", "0") == "1":
        try:
            out.append(F5Cloner())
        except Exception as e:
            print(f"   [held-out cloner] F5-TTS unavailable: {e}")
    if os.environ.get("MEDUSA_EXTRA_CLONER_CMD"):
        out.append(CommandCloner(os.environ.get("MEDUSA_EXTRA_CLONER_NAME", "EXTRA"), os.environ["MEDUSA_EXTRA_CLONER_CMD"]))
    return out


def load_audio(path):
    return ev.load_wav(path, DEVICE)


def save_audio(path, waveform):
    save_reference(path, waveform)


def ref_text_of(path):
    transcript = Path(path).with_suffix(".txt")
    return transcript.read_text().strip() if transcript.is_file() else None


def clone_to_file(cloner, text, ref, out):
    out = Path(out)
    temporary = out.with_suffix(".partial.wav")
    try:
        cloner.clone(text, str(ref), str(temporary))
        audio, rate = sf.read(temporary, dtype="float32")
        if not len(audio) or not np.isfinite(audio).all() or rate <= 0:
            raise ValueError("Invalid synthesized WAV")
        if not np.any(audio):
            raise ValueError("Silent synthesized WAV; record synthesis failure separately")
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)


def fam_of(cond, exps):
    if cond.startswith("CTL_"):
        return "control_" + cond[4:].split("__")[0]
    return exps.get(cond, {}).get("family", cond)


RUN_CODE = Path(__file__).resolve().parent


def select_inputs(directory, stems=None, max_files=0):
    paths = sorted(Path(directory).glob("*.wav"))
    if stems:
        available = {p.stem: p for p in paths}
        if len(set(stems)) != len(stems) or set(stems) - available.keys():
            raise ValueError("Requested input stems must be unique and present")
        paths = [available[stem] for stem in stems]
    if max_files:
        paths = paths[:max_files]
    if not paths:
        raise ValueError("No inputs. Run python scripts/prepare_librispeech.py first.")
    return paths


def condition_registry(exps, refs, families):
    conditions = {k: {"hash": cfg_hash(c), "kind": "method", "ref": None} for k, c in exps.items()}
    for r in refs:
        for family in families:
            if family in ev.UNMATCHED_CONTROLS:
                continue
            conditions[f"CTL_{family}__{r}"] = {"hash": cfg_hash([exps[r], family]), "kind": "control", "ref": r}
    for family in families:
        if family in ev.UNMATCHED_CONTROLS:
            conditions[f"CTL_{family}"] = {"hash": cfg_hash(family), "kind": "control", "ref": None}
    return conditions


def require_models(requested, loaded, label):
    missing = set(requested) - set(loaded)
    if missing:
        raise RuntimeError(f"Required {label} unavailable: {', '.join(sorted(missing))}")


def write_csv(output, filename, rows):
    target = Path(output) / filename
    temporary = target.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(target)


def cloner_requests(args):
    names = list(args.cloners or COQUI_MODELS)
    external = {}
    if os.environ.get("MEDUSA_F5", "0") == "1":
        external["F5TTS"] = {"limit_seconds": 12, "revision": os.environ.get("MEDUSA_F5_REVISION")}
    if os.environ.get("MEDUSA_EXTRA_CLONER_CMD"):
        name = os.environ.get("MEDUSA_EXTRA_CLONER_NAME", "EXTRA")
        if name in names or not name.replace("_", "").isalnum():
            raise ValueError("External cloner name must be unique and alphanumeric")
        limit = float(os.environ.get("MEDUSA_EXTRA_CLONER_LIMIT_SEC", "0"))
        revision = os.environ.get("MEDUSA_EXTRA_CLONER_REVISION")
        if limit <= 0 or not revision:
            raise ValueError("Declare external cloner revision and reference limit.")
        external[name] = {"limit_seconds": limit, "revision": revision,
                          "command_sha256": hashlib.sha256(os.environ["MEDUSA_EXTRA_CLONER_CMD"].encode()).hexdigest()}
    if any(not value["revision"] for value in external.values()):
        raise ValueError("Declare the F5-TTS implementation/checkpoint revision.")
    return names, external


def cuda_memory():
    if DEVICE != "cuda":
        return {}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def run(args):
    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    texts = CLONE_TEXTS[:args.texts]
    exps, refs = build_experiments(args.profile, legacy=args.legacy)
    if args.historical_grid:
        archived = json.loads(Path(args.historical_grid).read_text())
        exps, refs = archived["experiments"], archived["control_refs"]
    if args.profile in {"cuda_preflight", "development_pilot"}:
        if not args.historical_grid or DEVICE != "cuda":
            raise ValueError("GPU validation profiles require the fixed research grid and CUDA")
        if args.profile == "cuda_preflight":
            exps = {name: {**cfg, "iterations": 2, "whisper_interval": 1} for name, cfg in exps.items()}
        if args.no_wer or args.pesq_floor is not None:
            raise ValueError("GPU validation profiles require WER and the fixed checkpoint gates")
    if args.pesq_floor is not None:
        for cfg in exps.values():
            cfg["pesq_min"] = args.pesq_floor
    coqui_names, external = cloner_requests(args)
    required_cloners = coqui_names + list(external)
    limit = min([MAX_DURATION_SEC] + [item["limit_seconds"] for item in external.values()])
    paths = select_inputs(INPUT_DIR, args.files, args.max_files)
    names = {p: p.stem for p in paths}
    spk = {p: ev.speaker_of(p) for p in paths}
    split = {p: ev.split_of(spk[p], DEV_FRAC) for p in paths}
    if args.profile in {"cuda_preflight", "development_pilot"} and set(split.values()) != {"dev"}:
        raise ValueError("GPU validation must use only development speakers")
    calibration_paths = select_inputs(args.calibration_dir) if args.calibration_dir else [p for p in paths if split[p] == "dev"]
    cal_speakers = sorted({ev.speaker_of(p) for p in calibration_paths})
    if len(cal_speakers) < 2:
        raise ValueError("Calibration requires at least two speakers.")
    if args.calibration_dir and set(cal_speakers) & set(spk.values()):
        raise ValueError("Independent calibration speakers overlap the benchmark cohort.")
    required_heldout = list(args.heldout)
    required_seen = list(ev.SEEN_VERIFIERS)
    families = list(args.controls)
    if any(len(items) != len(set(items)) for items in (coqui_names, required_heldout, families)):
        raise ValueError("Cloner, verifier and control lists may not contain duplicates")
    conds = condition_registry(exps, refs, families)
    need_clenc = any(c.get("verifier_set") == "base+cloner" for c in exps.values())
    required_adapters = [name for cl, name in (("XTTS", "xtts_enc"), ("YourTTS", "yourtts_enc"))
                         if need_clenc and cl in coqui_names]
    if need_clenc and not required_adapters:
        raise ValueError("Cloner-encoder configurations require a named Coqui cloner.")
    reference_inputs = {p.stem: inspect_reference(p, limit) for p in paths}
    calibration_inputs = {p.stem: inspect_reference(p, limit) for p in calibration_paths}
    runtime = {"python": platform.python_version(), "platform": platform.system(),
               "machine": platform.machine(), "cuda_build": torch.version.cuda,
               "cuda_device": torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") else None,
               "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
               if ev._have_ffmpeg() else None}
    if DEVICE == "cuda":
        from importlib.metadata import distributions
        runtime["installed_distributions"] = sorted(
            (d.metadata["Name"].lower(), d.version) for d in distributions() if d.metadata["Name"])
    plan = {"code_version": CODE_VERSION, "profile": args.profile, "seeds": seeds, "texts": texts, "device": DEVICE,
            "source_sha256": {p.name: sha256(p) for p in sorted(RUN_CODE.glob("*.py"))},
            "packages": package_versions(), "runtime": runtime, "torch": torch.__version__,
            "reference_policy": {"mode": "full_utterance", "sample_rate": SR, "channels": 1,
                                 "resample": "band-limited", "amplitude": "clip to [-1,1]", "storage": "FLOAT WAV",
                                 "max_seconds": limit, "over_limit": "reject; supply aligned segments",
                                 "XTTS_max_ref_len": MAX_DURATION_SEC, "XTTS_gpt_cond_len": MAX_DURATION_SEC,
                                 "XTTS_sound_norm_refs": False},
            "reference_inputs": reference_inputs, "calibration_inputs": calibration_inputs,
            "input_sha256": {name: info["source_sha256"] for name, info in reference_inputs.items()},
            "n_files": len(paths), "n_speakers": len(set(spk.values())), "dev_frac": DEV_FRAC,
            "splits": {spk[p]: split[p] for p in paths}, "experiments": exps, "control_refs": refs,
            "conditions": conds, "control_families": families, "requested_cloners": required_cloners,
            "requested_seen_verifiers": required_seen, "requested_heldout_verifiers": required_heldout,
            "requested_cloner_encoders": required_adapters, "external_cloners": external,
            "verifier_revisions": ev.VERIFIER_REVISIONS, "calibration_speakers": cal_speakers,
            "calibration_policy": "independent speakers" if args.calibration_dir else "development speakers",
            "ffmpeg": ev._have_ffmpeg(), "wer_model": WER_MODEL, "no_wer": args.no_wer, "utmos": args.utmos,
            "robustness": args.robustness, "robust_speakers": args.robust_speakers, "listening_test": args.listening_test,
            "synthesis_seed_policy": "SHA256(first seed, stem, cloner, prompt), shared across conditions",
            "expected_protection_rows": len(paths) * len(seeds) * len(conds),
            "expected_baseline_clones": len(paths) * len(texts) * len(required_cloners),
            "expected_clone_rows": len(paths) * len(seeds) * len(conds) * len(texts) * len(required_cloners)}
    if getattr(args, "expected_model_identity", None):
        plan["expected_model_identity_sha256"] = sha256(args.expected_model_identity)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    state = RunState(OUTPUT_DIR, plan, args.resume)
    try:
        execute(args, state, paths, names, spk, split, calibration_paths, coqui_names, required_cloners,
                required_seen, required_heldout, required_adapters, exps, refs, conds, seeds, texts, limit)
    except BaseException as exc:
        state.update(state.manifest["stage"], "incomplete", error=str(exc),
                     minutes=round((time.time() - t0) / 60, 2), cuda_memory=cuda_memory())
        raise
    else:
        state.update("finished", "complete", minutes=round((time.time() - t0) / 60, 2), cuda_memory=cuda_memory())
        print(f"Complete run. Outputs: {OUTPUT_DIR}")
        return state.manifest
    finally:
        state.close()


def model_identity(sb, heldout, coqui, whisper_names, external_cloners):
    """Fingerprint the exact loaded models and verified Whisper downloads."""
    verifier_hashes = {n: getattr(v, "_medusa_checkpoint_hashes", {}) for n, v in {**sb, **heldout}.items()}
    if DEVICE == "cuda" and not all(verifier_hashes.values()):
        raise RuntimeError("A required verifier has no verified checkpoint identity")
    if DEVICE == "cuda":
        for name, verifier in sb.items():
            if not all(p.device.type == "cuda" for p in verifier.parameters()):
                raise RuntimeError(f"{name} weights are not all on CUDA")
    model_ids = {"verifier_revisions": ev.VERIFIER_REVISIONS,
                 "verifier_checkpoints": verifier_hashes,
                 "coqui_checkpoints": {n: getattr(t, "_medusa_checkpoint_hashes", {}) for n, t in coqui.items()},
                 "coqui_sources": {n: getattr(t, "_medusa_checkpoint_source", {}) for n, t in coqui.items()},
                 "external_cloners": external_cloners}
    if whisper_names:
        import whisper
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"
        model_ids["whisper_checkpoints"] = {}
        for name in sorted(whisper_names):
            url = whisper._MODELS[name]
            # The official download helper checks the SHA256 encoded in the model URL.
            checkpoint = Path(whisper._download(url, str(root), False))
            digest = sha256(checkpoint)
            if digest != url.split("/")[-2]:
                raise RuntimeError(f"Whisper checkpoint identity mismatch: {name}")
            model_ids["whisper_checkpoints"][name] = digest
    return model_ids


def execute(args, state, source_paths, names, spk, split, calibration_paths, coqui_names, requested_cloners,
            required_seen, required_heldout, required_adapters, exps, refs, conds, seeds, texts, limit):
    output = state.directory
    state.update("preflight")
    if "MP3" in args.controls and not ev._have_ffmpeg():
        raise RuntimeError("Requested MP3 control requires FFmpeg. Install it or explicitly choose a different control set.")
    initialize_optimizer_runtime()
    sb = ev.load_speechbrain_verifiers(DEVICE)
    state.update("preflight", loaded_optimization_verifiers=list(sb))
    require_models(required_seen, sb, "optimization verifiers")
    heldout = ev.load_heldout_verifiers(DEVICE, required_heldout)
    state.update("preflight", loaded_heldout_verifiers=list(heldout))
    require_models(required_heldout, heldout, "held-out verifiers")
    coqui = load_coqui(coqui_names)
    cloners = [CoquiCloner(n, t) for n, t in coqui.items()] + load_heldout_cloners()
    state.update("preflight", loaded_cloners=[c.name for c in cloners],
                 loaded_verifiers=list(sb) + list(heldout))
    require_models(requested_cloners, [c.name for c in cloners], "cloners")
    adapters = ev.cloner_encoder_adapters(coqui, DEVICE) if required_adapters else {}
    state.update("preflight", loaded_cloner_encoders=list(adapters))
    require_models(required_adapters, adapters, "cloner encoders")
    # Select exactly the preregistered group, even if a loader exposes more models.
    sb = {n: sb[n] for n in required_seen}
    heldout = {n: heldout[n] for n in required_heldout}
    adapters = {n: adapters[n] for n in required_adapters}
    train_verifiers = {**sb, **adapters}
    eval_verifiers = {**train_verifiers, **heldout}
    groups = {"seen": list(sb), "heldout": list(heldout)}
    if adapters:
        groups["clenc"] = list(adapters)
    train_sets = {"base": list(sb), "base+cloner": list(train_verifiers)}
    whisper_names = {"tiny"} if any(c.get("content_preserve", 0) or c.get("content_ce", 0) for c in exps.values()) else set()
    if not args.no_wer:
        whisper_names.add(WER_MODEL)
    model_ids = model_identity(sb, heldout, coqui, whisper_names, state.plan["external_cloners"])
    expected_identity = getattr(args, "expected_model_identity", None)
    if expected_identity and json.loads(Path(expected_identity).read_text()) != model_ids:
        raise RuntimeError("Loaded checkpoint identities differ from the approved validation run")
    identity_file = output / "model_identity.json"
    if identity_file.exists() and json.loads(identity_file.read_text()) != model_ids:
        raise ValueError("Loaded model identity differs from prior run; use a fresh output directory.")
    atomic_json(identity_file, model_ids)
    state.update("references", eval_groups=groups, train_encoders=list(train_verifiers), model_identity=model_ids)

    # Canonicalize all clean references once. The same files are passed to all stages.
    reference_dir = output / "references"
    reference_dir.mkdir(exist_ok=True)
    cal_dir = output / "calibration_references"
    cal_dir.mkdir(exist_ok=True)
    input_map, metadata = {}, {}
    for p in source_paths:
        target = reference_dir / p.name
        metadata[p.stem] = canonicalize(p, target, limit)
        input_map[p] = str(target)
    cal_canonical, cal_metadata = [], {}
    for p in calibration_paths:
        if not args.calibration_dir:
            cal_canonical.append(input_map[p])
            cal_metadata[p.stem] = dict(metadata[p.stem])
        else:
            target = cal_dir / p.name
            cal_metadata[p.stem] = canonicalize(p, target, limit)
            cal_canonical.append(str(target))
    need_w = any(c.get("content_preserve", 0) or c.get("content_ce", 0) for c in exps.values())
    transcripts = {}
    for p in source_paths:
        txt = ref_text_of(str(p))
        origin = "ground_truth" if txt else "none"
        if not txt and (need_w or not args.no_wer):
            txt = ev.transcribe(load_audio(input_map[p]), WER_MODEL, DEVICE)
            if not txt:
                raise ValueError(f"Could not obtain a reference transcript for {p.stem}")
            origin = "asr_of_original"
        transcripts[p] = txt
        metadata[p.stem]["transcript_origin"] = origin
        if txt:
            target = Path(input_map[p]).with_suffix(".txt")
            target.write_text(txt)
            metadata[p.stem]["canonical_transcript_sha256"] = sha256(target)
    state.update("calibration", references=metadata, calibration_references=cal_metadata)
    # Calibration is part of the scientific run identity. Reuse its verified exact
    # scores across sessions rather than changing thresholds due to numeric jitter.
    calibration_path = output / "calibration.json"
    pair_score_path = output / "calibration_scores.csv"
    calibration_dependency = [sha256(identity_file)] + [sha256(p) for p in cal_canonical]
    if (state.reusable("calibration:summary", calibration_path, calibration_dependency)
            and state.reusable("calibration:pairs", pair_score_path, calibration_dependency)):
        calib = json.loads(calibration_path.read_text())
    else:
        calibration_scores = []
        calibration_start = time.perf_counter()
        calib = ev.calibrate(eval_verifiers, cal_canonical, DEVICE, scores=calibration_scores)
        write_csv(output, "calibration_scores.csv", calibration_scores)
        atomic_json(calibration_path, calib)
        state.record("calibration:summary", "calibration", "success", path=calibration_path,
                     dependency=calibration_dependency,
                     info={"secs": round(time.perf_counter() - calibration_start, 2), **cuda_memory()})
        state.record("calibration:pairs", "calibration", "success", path=pair_score_path,
                     dependency=calibration_dependency)
    weak_calibration = any(c["n_gen"] < 10 or c["n_imp"] < 10 for c in calib.values())
    state.update("protection", calibration=calib, weak_calibration=weak_calibration)

    needs_mfcc = any("mcd" in cfg or "delta_mfcc" in cfg for cfg in exps.values())
    mfcc_t = T.MFCC(sample_rate=SR, n_mfcc=40, melkwargs={"n_mels": 80}).to(DEVICE) if needs_mfcc else None
    mel_ts = [T.MelSpectrogram(sample_rate=SR, n_fft=n, hop_length=h, n_mels=80).to(DEVICE)
              for n, h in [(512, 128), (1024, 256), (2048, 512)]]
    calib_digest = sha256(output / "calibration.json")

    def protected_path(base, cond, seed):
        return output / f"prot_{base}_{cond}_{conds[cond]['hash']}_s{seed}.wav"

    def clone_path(base, cond, cloner, prompt, seed=None):
        tag = "BASELINE" if cond == "BASELINE" else f"{cond}_{conds[cond]['hash']}_s{seed}"
        return output / f"clone_{base}_{tag}_{cloner}_t{prompt}.wav"

    state.update("protection", model_load_and_calibration_cuda_memory=cuda_memory())
    train_log, control_log = [], []
    for p in source_paths:
        base = names[p]
        wav = load_audio(input_map[p])
        ctx = None
        ref_dependency = [metadata[base]["canonical_sha256"], metadata[base].get("canonical_transcript_sha256"), calib_digest]
        for seed in seeds:
            achieved = {}
            for condition, meta in conds.items():
                path = protected_path(base, condition, seed)
                job = path.name
                dep = list(ref_dependency)
                if meta["ref"]:
                    if meta["ref"] not in achieved:
                        state.record(job, "protection", "blocked", error="Target method output unavailable")
                        continue
                    dep.append(sha256(protected_path(base, meta["ref"], seed)))
                if state.reusable(job, path, dep):
                    info = state.jobs[job]["info"]
                else:
                    try:
                        seed_everything(seed)
                        start = time.perf_counter()
                        if DEVICE == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                        if meta["kind"] == "method":
                            if ctx is None:
                                with torch.no_grad():
                                    embs = {n: v.encode_batch(wav) for n, v in train_verifiers.items()}
                                pack = prepare_whisper_targets(wav, transcripts[p], DEVICE) if need_w else None
                                ctx = dict(verifiers=train_verifiers, embs_orig=embs, train_sets=train_sets, calib=calib,
                                           mfcc_t=mfcc_t, mel_ts=mel_ts, whisper_pack=pack, ref_text=transcripts[p])
                            protected, info = train_one(wav, exps[condition], ctx)
                        else:
                            family = condition[4:].split("__")[0]
                            target = achieved[meta["ref"]] if meta["ref"] else 4.0
                            protected, _, strength = ev.make_matched_control(family, wav, target, seed)
                            protected = protected.clamp(-1, 1)
                            info = {"target_pesq": target if meta["ref"] else None, "strength": strength}
                        validate_reference_output(wav, protected)
                        save_audio(path, protected)
                        if DEVICE == "cuda":
                            torch.cuda.synchronize()
                        info.update(pesq=pesq_wb(wav, protected), secs=round(time.perf_counter() - start, 2),
                                    **cuda_memory())
                        if not np.isfinite(info["pesq"]):
                            raise ValueError("Reference quality could not be measured")
                        state.record(job, "protection", "success", path=path, dependency=dep, info=info)
                    except Exception as exc:
                        state.record(job, "protection", "failed", error=str(exc))
                        print(f"Failed {job}: {exc}", file=sys.stderr)
                        traceback.print_exc()
                        continue
                achieved[condition] = info["pesq"]
                row = {"file": base, "cond": condition, "seed": seed, **info}
                (train_log if meta["kind"] == "method" else control_log).append(row)
                write_csv(output, "train_log.csv", train_log)
                if control_log:
                    write_csv(output, "control_log.csv", control_log)
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
        state.update("protection", achieved_protection_rows=len(train_log) + len(control_log))

    state.update("synthesis")
    failures = []
    for p in source_paths:
        base = names[p]
        work = [("BASELINE", None, Path(input_map[p]))]
        work.extend((condition, seed, protected_path(base, condition, seed)) for seed in seeds for condition in conds)
        for condition, seed, ref in work:
            for cloner in cloners:
                for k, text in enumerate(texts):
                    target = clone_path(base, condition, cloner.name, k, seed)
                    job = target.name
                    if condition != "BASELINE" and state.jobs.get(ref.name, {}).get("status") != "success":
                        state.record(job, "synthesis", "blocked", error="Protected reference unavailable")
                        continue
                    dependency = sha256(ref)
                    if state.reusable(job, target, dependency):
                        continue
                    try:
                        seed_everything(synthesis_seed(seeds[0], base, cloner.name, k))
                        if DEVICE == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        clone_to_file(cloner, text, ref, target)
                        if DEVICE == "cuda":
                            torch.cuda.synchronize()
                        state.record(job, "synthesis", "success", path=target, dependency=dependency,
                                     info={"secs": round(time.perf_counter() - start, 2), **cuda_memory()})
                    except Exception as exc:
                        state.record(job, "synthesis", "failed", error=str(exc))
                        traceback.print_exc()
                        failures.append({"File": base, "Condition": condition, "Cloner": cloner.name, "Text": k, "Error": str(exc)})
                        write_csv(output, "synthesis_failures.csv", failures)
        state.update("synthesis")

    current_failures = [r for r in state.jobs.values() if r["stage"] == "synthesis" and r["status"] != "success"]
    write_csv(output, "synthesis_failures.csv", current_failures)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    state.update("evaluation", synthesis_failures=len(current_failures))
    prot_rows, clone_rows, score_rows, clean_rows = [], [], [], []
    baseline_scores = {}
    cached_baseline_count = 0
    evaluation_dir = output / "evaluation_cache"
    evaluation_dir.mkdir(exist_ok=True)
    quality_required = ["PESQ", "STOI", "SNR_dB"] + ([] if args.no_wer else ["WER"])
    if args.utmos:
        quality_required.append("UTMOS")

    def quality_metrics(wav, candidate, p, with_utmos):
        result = ev.audio_metrics(wav, candidate, DEVICE, transcripts[p], WER_MODEL,
                                  with_wer=not args.no_wer, with_utmos=with_utmos)
        if "WER_ref" in result:
            result["WER_ref"] = metadata[p.stem]["transcript_origin"]
        required = quality_required if with_utmos else [k for k in quality_required if k != "UTMOS"]
        if not all(np.isfinite(result.get(k, np.nan)) for k in required):
            raise ValueError("One or more requested quality metrics are missing or nonfinite")
        return result

    for p in source_paths:
        base = names[p]
        # Reuse a completed per-file evaluation only when every source artifact has
        # the same recorded digest. Missing/failed synthesis remains incomplete.
        artifact_paths = [protected_path(base, condition, seed) for seed in seeds for condition in conds]
        artifact_paths += [clone_path(base, "BASELINE", c.name, k) for c in cloners for k in range(len(texts))]
        artifact_paths += [clone_path(base, condition, c.name, k, seed)
                           for seed in seeds for condition in conds for c in cloners for k in range(len(texts))]
        dependency = [metadata[base]["canonical_sha256"], metadata[base].get("canonical_transcript_sha256"),
                      calib_digest] + [state.jobs.get(path.name, {}).get("sha256") for path in artifact_paths]
        cache_path = evaluation_dir / f"{base}.json"
        cache_job = "evaluation:" + base
        if all(dependency[i] is not None for i in range(2, len(dependency))) and state.reusable(cache_job, cache_path, dependency):
            cached = json.loads(cache_path.read_text())
            prot_rows.extend(cached["quality"])
            clone_rows.extend(cached["clones"])
            score_rows.extend(cached["scores"])
            clean_rows.extend(cached["clean"])
            cached_baseline_count += cached["baseline_count"]
            continue
        evaluation_start = time.perf_counter()
        starts = (len(prot_rows), len(clone_rows), len(score_rows), len(clean_rows), len(baseline_scores))
        wav = load_audio(input_map[p])
        emb = {n: ev.embed(v, wav) for n, v in eval_verifiers.items()}
        identity = {"Speaker": spk[p], "File": base, "Split": split[p]}
        try:
            clean_rows.append({**identity, **quality_metrics(wav, wav, p, False)})
            state.record("clean_quality:" + base, "evaluation", "success")
        except Exception as exc:
            state.record("clean_quality:" + base, "evaluation", "failed", error=str(exc))
        for cloner in cloners:
            for k in range(len(texts)):
                baseline_path = clone_path(base, "BASELINE", cloner.name, k)
                if state.jobs.get(baseline_path.name, {}).get("status") != "success":
                    continue
                try:
                    scores = ev.encoder_cosines(eval_verifiers, emb, ev.load_wav(baseline_path, DEVICE))
                    if not all(np.isfinite(v) for v in scores.values()):
                        raise ValueError("Nonfinite verifier score")
                    baseline_scores[(base, cloner.name, k)] = scores
                    state.record("baseline_score:" + baseline_path.name, "evaluation", "success")
                except Exception as exc:
                    state.record("baseline_score:" + baseline_path.name, "evaluation", "failed", error=str(exc))
        for seed in seeds:
            for condition, meta in conds.items():
                pp = protected_path(base, condition, seed)
                row = {**identity, "Condition": condition, "Seed": seed, "Family": fam_of(condition, exps),
                       "Kind": meta["kind"]}
                if state.jobs.get(pp.name, {}).get("status") == "success":
                    try:
                        pw = load_audio(pp)
                        row.update(quality_metrics(wav, pw, p, args.utmos))
                        if meta["kind"] == "method":
                            info = state.jobs[pp.name]["info"]
                            cfg = exps[condition]
                            relative_rms = float((pw - wav).norm() / wav.norm().clamp_min(1e-12))
                            gate = bool(row["SNR_dB"] >= cfg.get("snr_min", 20) and
                                        (cfg.get("pesq_min") is None or row["PESQ"] >= cfg["pesq_min"]))
                            row.update(Selection=info["selected"], Relative_RMS=relative_rms,
                                       Nontrivial=relative_rms > 1e-5, Quality_Gate_Pass=gate,
                                       Nontrivial_Gate_Pass=gate and relative_rms > 1e-5)
                            if info["selected"] == "gated" and not gate:
                                raise ValueError("Saved gated checkpoint fails its declared quality constraints")
                        cosine = ev.encoder_cosines(eval_verifiers, emb, pw)
                        if not all(np.isfinite(v) for v in cosine.values()):
                            raise ValueError("Nonfinite reference cosine")
                        for group, members in groups.items():
                            row[f"Cos_prot_{group}"] = float(np.mean([cosine[n] for n in members]))
                        prot_rows.append(row)
                        state.record("quality:" + pp.name, "evaluation", "success")
                    except Exception as exc:
                        state.record("quality:" + pp.name, "evaluation", "failed", error=str(exc))
                for cloner in cloners:
                    for k in range(len(texts)):
                        cp = clone_path(base, condition, cloner.name, k, seed)
                        bl = baseline_scores.get((base, cloner.name, k))
                        if state.jobs.get(cp.name, {}).get("status") != "success" or bl is None:
                            state.record("score:" + cp.name, "evaluation", "blocked", error="Synthesis or baseline missing")
                            continue
                        try:
                            c = ev.encoder_cosines(eval_verifiers, emb, ev.load_wav(cp, DEVICE))
                            if not all(np.isfinite(v) for v in c.values()):
                                raise ValueError("Nonfinite clone cosine")
                            trial = {**identity, "Condition": condition, "Seed": seed, "Cloner": cloner.name,
                                     "ClonerSet": "heldout" if cloner.heldout else "seen", "Text": k}
                            clone_rows.append({**trial, **ev.drop_metrics(c, bl, calib, groups)})
                            for group, members in groups.items():
                                for name in members:
                                    score_rows.append({**trial, "Group": group, "Verifier": name,
                                                       "CleanCloneCosine": bl[name], "ProtectedCloneCosine": c[name],
                                                       "Threshold": calib[name]["thr"], "ImpostorMean": calib[name]["imp_mean"]})
                            state.record("score:" + cp.name, "evaluation", "success")
                        except Exception as exc:
                            state.record("score:" + cp.name, "evaluation", "failed", error=str(exc))
        file_quality, file_clones, file_scores, file_clean = (
            prot_rows[starts[0]:], clone_rows[starts[1]:], score_rows[starts[2]:], clean_rows[starts[3]:])
        base_count = len(baseline_scores) - starts[4]
        expected_quality = len(seeds) * len(conds)
        expected_baselines = len(cloners) * len(texts)
        expected_clones = expected_quality * expected_baselines
        if (len(file_quality), len(file_clones), len(file_clean), base_count) == (expected_quality, expected_clones, 1, expected_baselines):
            atomic_json(cache_path, {"quality": file_quality, "clones": file_clones, "scores": file_scores,
                                     "clean": file_clean, "baseline_count": base_count})
            state.record(cache_job, "evaluation", "success", path=cache_path, dependency=dependency,
                         info={"secs": round(time.perf_counter() - evaluation_start, 2), **cuda_memory()})
        else:
            state.record(cache_job, "evaluation", "failed", error="Incomplete per-file measurements")
        state.update("evaluation", achieved_clone_rows=len(clone_rows), quality_rows=len(prot_rows))

    write_csv(output, "protection_individual.csv", prot_rows)
    write_csv(output, "clone_individual.csv", clone_rows)
    write_csv(output, "verifier_scores.csv", score_rows)
    write_csv(output, "clean_reference_quality.csv", clean_rows)
    dfp, dfc = pd.DataFrame(prot_rows), pd.DataFrame(clone_rows)
    counts = {"quality_rows": len(dfp), "clone_rows": len(dfc), "baseline_scores": len(baseline_scores) + cached_baseline_count,
              "clean_quality_rows": len(clean_rows)}
    coverage = {"expected": {"quality_rows": state.plan["expected_protection_rows"],
                              "clone_rows": state.plan["expected_clone_rows"],
                              "baseline_scores": state.plan["expected_baseline_clones"],
                              "clean_quality_rows": len(source_paths)}, "observed": counts}
    successful = dfc.groupby("Cloner").size().to_dict() if not dfc.empty else {}
    state.update("evaluation", coverage=coverage, successful_cloners=successful,
                 evaluation_cuda_memory=cuda_memory())
    if DEVICE == "cuda":
        memory_samples = [state.manifest.get("model_load_and_calibration_cuda_memory", {}), cuda_memory()]
        memory_samples.extend(r.get("info", {}) for r in state.jobs.values())
        state.update("evaluation", overall_cuda_memory={
            k: max(sample.get(k, 0) for sample in memory_samples)
            for k in ("peak_allocated_bytes", "peak_reserved_bytes")})
    if counts != coverage["expected"] or any(r["status"] != "success" for r in state.jobs.values()
                                              if r["stage"] in {"protection", "synthesis", "evaluation"}):
        raise RuntimeError("Incomplete experiment. Inspect coverage and jobs.jsonl; resume may retry failed jobs.")
    # Missing normalized drops are explicitly counted, never replaced with seen scores.
    for group in groups:
        if f"Norm_Drop_{group}" not in dfc:
            dfc[f"Norm_Drop_{group}"] = np.nan
    summarize_run(output, dfp, dfc, state.manifest)
    state.update("evaluation", independent_calibration=bool(args.calibration_dir),
                 integration_only=args.profile in {"integration", "smoke", "cuda_preflight", "development_pilot"}, summaries_written=True)

    if args.robustness:
        state.update("robustness")
        robustness(args, state, source_paths, names, spk, split, input_map, eval_verifiers, groups, calib,
                   cloners, refs, protected_path, clone_path, seeds[0], texts[0])

    if args.listening_test:
        state.update("listening")
        items = []
        for p in [p for p in source_paths if split[p] == "test"][:8]:
            items.append({"speaker": spk[p], "condition": "ORIGINAL", "path": input_map[p]})
            for condition in conds:
                if condition in refs[:1] or (refs and condition.endswith("__" + refs[0])):
                    items.append({"speaker": spk[p], "condition": condition,
                                  "path": protected_path(names[p], condition, seeds[0])})
        if not items:
            raise ValueError("Listening package requires test speakers")
        ev.make_listening_test(items, output / "listening_test")


def summarize_run(output, quality, clones, manifest):
    """Separate cloners for inference, retain pooled tables for historical inspection."""
    audio_cols = ["PESQ", "STOI", "SNR_dB", "UTMOS", "WER", "MCD_Prot", "Cos_prot_seen", "Cos_prot_heldout"]
    drop_cols = [c for c in clones.columns if c.startswith(("Norm_Drop_", "ASR_", "Cos_", "Baseline_", "New_Rejection_"))]
    groups = {"all": clones}
    groups.update({f"model-{name}": group for name, group in clones.groupby("Cloner")})
    for name in ("seen", "heldout"):
        subset = clones[clones.ClonerSet == name]
        if not subset.empty:
            groups[name] = subset
    family_map = {k: fam_of(k, manifest["experiments"]) for k in manifest["conditions"]}
    selections = []
    for name, rows in groups.items():
        summaries = {}
        for split in ("all", "dev", "test"):
            selection = None if split == "all" else split
            sa = ev.summarize(quality, audio_cols, selection)
            sd = ev.summarize(rows, drop_cols, selection)
            if sa.empty or sd.empty:
                continue
            merged = sa.merge(sd.drop(columns=["n_speakers"]), on="Condition", how="inner")
            merged["Family"] = merged.Condition.map(family_map)
            summaries[split] = merged
            merged.to_csv(output / f"summary_{split}_cloners-{name}.csv", index=False)
        if "all" in summaries:
            frontier, _ = ev.pareto_frontier(summaries["all"], defense="Norm_Drop_heldout")
            frontier.to_csv(output / f"pareto_frontier_{name}.csv", index=False)
        if "dev" in summaries and "test" in summaries:
            dev, test = summaries["dev"], summaries["test"].set_index("Condition")
            methods = dev[dev.Condition.isin(manifest["experiments"])]
            for floor in (2.5, 3.0):
                eligible = methods[methods.PESQ.ge(floor) & methods.SNR_dB.ge(20)].dropna(subset=["Norm_Drop_heldout"])
                for family, group in eligible.groupby("Family"):
                    chosen = group.sort_values("Norm_Drop_heldout", ascending=False).iloc[0]
                    value = test.loc[chosen.Condition]
                    selections.append({"cloners": name, "pesq_floor": floor, "snr_floor": 20, "family": family,
                                       "chosen_on_dev": chosen.Condition, "dev_Norm_Drop_heldout": chosen.Norm_Drop_heldout,
                                       "test_Norm_Drop_heldout": value.Norm_Drop_heldout,
                                       "test_PESQ": value.PESQ, "test_SNR": value.SNR_dB})
    if selections:
        write_csv(output, "dev_to_test_selection.csv", selections)
    from .analysis import analyze
    analyze(output, output / "analysis", plots=True, allow_running=True)


def robustness(args, state, paths, names, spk, split, input_map, verifiers, groups, calib, cloners,
               refs, protected_path, clone_path, seed, text):
    """Explicit first-seed/first-prompt robustness on one input per selected test speaker."""
    output = state.directory
    use = sorted({spk[p]: p for p in reversed(paths) if split[p] == "test"}.values())[:args.robust_speakers]
    if not use or not refs:
        raise ValueError("Robustness requires test speakers and configured comparison methods")
    rows, failures = [], []
    expected = len(use) * len(ev.CHANNELS) * len(cloners) * len(refs)
    state.update("robustness", robustness_scope={"seed": seed, "prompt": 0, "files": [names[p] for p in use],
                                                 "channels": ev.CHANNELS, "methods": refs, "expected_rows": expected})
    for p in use:
        base = names[p]
        wav = load_audio(input_map[p])
        reference_embs = {n: ev.embed(v, wav) for n, v in verifiers.items()}
        for channel in ev.CHANNELS:
            for cloner in cloners:
                try:
                    baseline = ev.apply_channel(wav, channel, 0).clamp(-1, 1)
                    validate_reference_output(wav, baseline)
                    bp = output / f"rob_{base}_BASE_{channel}.wav"
                    save_audio(bp, baseline)
                    bo = output / f"robclone_{base}_BASE_{channel}_{cloner.name}.wav"
                    seed_everything(synthesis_seed(seed, base, cloner.name, 0))
                    clone_to_file(cloner, text, bp, bo)
                    bl = ev.encoder_cosines(verifiers, reference_embs, ev.load_wav(bo, DEVICE))
                    clean_bl = ev.encoder_cosines(verifiers, reference_embs, ev.load_wav(
                        clone_path(base, "BASELINE", cloner.name, 0), DEVICE))
                except Exception as exc:
                    failures.append({"File": base, "Channel": channel, "Cloner": cloner.name, "Error": str(exc)})
                    continue
                for method in refs:
                    job = f"rob:{base}:{channel}:{cloner.name}:{method}"
                    try:
                        protected = ev.apply_channel(load_audio(protected_path(base, method, seed)), channel, 0).clamp(-1, 1)
                        validate_reference_output(wav, protected)
                        ref = output / f"rob_{base}_{method}_{channel}.wav"
                        save_audio(ref, protected)
                        out = output / f"robclone_{base}_{method}_{channel}_{cloner.name}.wav"
                        seed_everything(synthesis_seed(seed, base, cloner.name, 0))
                        clone_to_file(cloner, text, ref, out)
                        cos = ev.encoder_cosines(verifiers, reference_embs, ev.load_wav(out, DEVICE))
                        rows.append({"Speaker": spk[p], "File": base, "Split": "test", "Condition": method,
                                     "Channel": channel, "Cloner": cloner.name,
                                     **{f"vsChannelBaseline_{k}": v for k, v in ev.drop_metrics(cos, bl, calib, groups).items()},
                                     **{f"vsCleanBaseline_{k}": v for k, v in ev.drop_metrics(cos, clean_bl, calib, groups).items()}})
                        state.record(job, "robustness", "success", path=out)
                    except Exception as exc:
                        state.record(job, "robustness", "failed", error=str(exc))
                        failures.append({"File": base, "Channel": channel, "Cloner": cloner.name, "Error": str(exc)})
            write_csv(output, "robustness_individual.csv", rows)
            if failures:
                write_csv(output, "robustness_failures.csv", failures)
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete robustness: {len(rows)}/{expected} paired results")
    result = pd.DataFrame(rows)
    result.groupby(["Condition", "Channel", "Cloner"])[[c for c in result if c.startswith("vs")]].mean().to_csv(
        output / "robustness_summary.csv")
    state.update("robustness", achieved_robustness_rows=len(rows))


def main():
    global DEVICE, INPUT_DIR, OUTPUT_DIR
    ap = argparse.ArgumentParser(description="Run a new Audio Medusa benchmark")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True, help="new directory for this run")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--profile", choices=["integration", "smoke", "core", "full", "cuda_preflight", "development_pilot"], default="core")
    ap.add_argument("--cloners", choices=list(COQUI_MODELS), nargs="+")
    ap.add_argument("--grid", "--historical-grid", dest="historical_grid", metavar="JSON",
                    help="load experiments and control_refs from a grid/manifest")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--texts", type=int, choices=range(1, len(CLONE_TEXTS) + 1), default=1)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--robust-speakers", type=int, default=6)
    ap.add_argument("--listening-test", action="store_true")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--no-wer", action="store_true")
    ap.add_argument("--utmos", action="store_true", help="opt in to loading the optional SpeechMOS hub model")
    ap.add_argument("--heldout", nargs="+", choices=ev.HELDOUT_VERIFIERS, default=list(ev.HELDOUT_VERIFIERS))
    ap.add_argument("--controls", nargs="+", choices=ev.CONTROL_FAMILIES + ev.UNMATCHED_CONTROLS,
                    default=ev.CONTROL_FAMILIES + ev.UNMATCHED_CONTROLS)
    ap.add_argument("--calibration-dir", help="independent labeled reference WAV directory")
    ap.add_argument("--files", nargs="+", help="restrict to listed input stems for integration checks")
    ap.add_argument("--pesq-floor", type=float, help="override configuration PESQ checkpoint floor")
    ap.add_argument("--expected-model-identity", type=Path, help="require the model identities of a prior validated run")
    ap.add_argument("--resume", action="store_true", help="resume only an identical run plan and model identity")
    args = ap.parse_args()
    DEVICE = resolve_device(args.device)
    INPUT_DIR, OUTPUT_DIR = args.input, args.output
    if Path(OUTPUT_DIR).exists() != args.resume:
        ap.error("Use a fresh --output directory, or --resume an existing matching run.")
    run(args)


if __name__ == "__main__":
    main()
