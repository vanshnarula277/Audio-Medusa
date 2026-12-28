"""A single length-preserving reference policy shared by all benchmark stages."""
from pathlib import Path

import soundfile as sf

from . import evaluation as ev
from .run_state import sha256

SR = 16000
MAX_DURATION_SEC = 30  # Whisper training windows and XTTS conditioning limit
MIN_SAMPLES = 1024


def inspect_reference(path, limit=MAX_DURATION_SEC):
    path = Path(path)
    info = sf.info(path)
    transcript = path.with_suffix(".txt")
    if info.duration > limit:
        raise ValueError(f"{path.name} exceeds {limit:g}s reference limit; prepare aligned audio and transcript segments.")
    if info.frames / info.samplerate * SR < MIN_SAMPLES:
        raise ValueError(f"{path.name} is too short for the signal-processing window")
    return {"source_sha256": sha256(path), "source_rate": info.samplerate,
            "source_channels": info.channels, "source_duration_seconds": info.duration,
            "transcript_sha256": sha256(transcript) if transcript.is_file() else None}


def save_reference(path, waveform):
    path = Path(path)
    temporary = path.with_suffix(".partial.wav")
    try:
        sf.write(temporary, waveform.detach().cpu().squeeze(0).numpy(), SR, subtype="FLOAT")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def canonicalize(path, target, limit=MAX_DURATION_SEC):
    metadata = inspect_reference(path, limit)
    waveform = ev.load_wav(path, "cpu")
    if not MIN_SAMPLES <= waveform.shape[-1] <= round(limit * SR):
        raise ValueError(f"{Path(path).name} violates the resampled reference limit")
    target = Path(target)
    if target.is_file():
        try:
            import torch
            values, rate = sf.read(target, dtype="float32", always_2d=True)
            previous = torch.from_numpy(values.T)
            identical = rate == SR and sf.info(target).subtype == "FLOAT" and torch.equal(previous, waveform)
        except Exception:
            identical = False
    else:
        identical = False
    if not identical:
        save_reference(target, waveform)
    return {**metadata, "canonical_sha256": sha256(target), "duration_seconds": waveform.shape[-1] / SR,
            "samples": waveform.shape[-1], "rate": SR, "channels": 1}


def validate_reference_output(reference, generated):
    if generated.shape != reference.shape:
        raise ValueError(f"Reference length changed: {reference.shape} versus {generated.shape}")
    import torch
    if not torch.isfinite(generated).all() or generated.abs().max() > 1:
        raise ValueError("Reference output must be finite and within [-1, 1]")
