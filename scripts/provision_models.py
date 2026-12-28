"""Real model provisioning and short/long CUDA numerical checks before benchmark."""
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from audio_medusa import benchmark as bm, evaluation as ev, training as tr
from audio_medusa.references import canonicalize
from audio_medusa.run_state import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def check(condition, label):
    if not condition:
        raise RuntimeError(label)


def provision(output, device, input_dir, stems, heldout):
    output.mkdir(parents=True, exist_ok=False)
    bm.DEVICE = bm.resolve_device(device)
    tr.initialize_optimizer_runtime()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    seen = ev.load_speechbrain_verifiers(device)
    eval_only = ev.load_heldout_verifiers(device, heldout)
    cloners = bm.load_coqui(["XTTS", "YourTTS"])
    bm.require_models(ev.SEEN_VERIFIERS, seen, "optimization verifiers")
    bm.require_models(heldout, eval_only, "held-out verifiers")
    bm.require_models(["XTTS", "YourTTS"], cloners, "cloners")
    identity = bm.model_identity(seen, eval_only, cloners, {"tiny", "base"}, {})
    if "resemblyzer" in heldout:
        check(identity["verifier_checkpoints"]["resemblyzer"]["pretrained.pt"] ==
              "39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e",
              "Resemblyzer weights differ from the verified pinned wheel")
    atomic_json(output / "model_identity.json", identity)
    result = {"status": "running", "device": device, "references": {}}
    atomic_json(output / "provisioning_receipt.json", result)
    with tempfile.TemporaryDirectory(prefix="medusa-provision-") as temp:
        temp = Path(temp)
        for stem in stems:
            source = input_dir / f"{stem}.wav"
            ref = temp / source.name
            metadata = canonicalize(source, ref)
            text = source.with_suffix(".txt").read_text().strip()
            check(bool(text), f"No ground-truth transcript for {stem}")
            wav = ev.load_wav(ref, device)
            entry = {"reference": metadata, "embeddings": {}, "gradient_norms": {}, "synthesis": {}}
            for name, verifier in {**seen, **eval_only}.items():
                embedding = ev.embed(verifier, wav)
                entry["embeddings"][name] = {"dimensions": embedding.numel(), "norm": float(embedding.norm())}
            # Use an actual differentiable verifier path and a fixed projection.
            # Nonsymmetric weights avoid the zero-gradient cosine-at-identity case.
            for name, verifier in seen.items():
                x = wav.detach().clone().requires_grad_(True)
                embedding = verifier.encode_batch(x).reshape(-1)
                weights = torch.linspace(-1, 1, embedding.numel(), device=device)
                grad, = torch.autograd.grad((embedding * weights).sum(), x)
                check(bool(torch.isfinite(grad).all() and grad.norm() > 0), f"Invalid gradient: {name}")
                entry["gradient_norms"][name] = float(grad.norm())
                del x, embedding, grad
            x = wav.detach().clone().requires_grad_(True)
            pack = tr.prepare_whisper_targets(wav, text, device)
            cosine, ce = tr.whisper_losses(x, pack, wav.shape[-1], device, want_ce=True)
            check(ce is not None and bool(torch.isfinite(cosine) & torch.isfinite(ce)), "Invalid Whisper losses")
            grad, = torch.autograd.grad(cosine + ce, x)
            check(bool(torch.isfinite(grad).all() and grad.norm() > 0), "Invalid Whisper gradient")
            entry["whisper"] = {"cosine": float(cosine.detach()), "ce": float(ce.detach()), "gradient_norm": float(grad.norm())}
            del x, grad, cosine, ce, pack
            # Exercise both cloners with identical reference and prompt policy.
            for name, tts in cloners.items():
                target = temp / f"{stem}-{name}.wav"
                bm.seed_everything(bm.synthesis_seed(42, stem, name, 0))
                bm.clone_to_file(bm.CoquiCloner(name, tts), bm.CLONE_TEXTS[0], ref, target)
                clone = ev.load_wav(target, device)
                entry["synthesis"][name] = {"samples_at_16khz": clone.shape[-1],
                                             "verifier_scores": ev.encoder_cosines({**seen, **eval_only},
                                                {n: ev.embed(v, wav) for n, v in {**seen, **eval_only}.items()}, clone)}
            # Check actual MP3 codec and metrics on the same full-length input.
            candidate = ev.codec_roundtrip(wav, "mp3", 64) if ev._have_ffmpeg() else wav
            metrics = ev.audio_metrics(wav, candidate, device, text, "base", with_wer=True, with_utmos=False)
            check(all(np.isfinite(metrics[k]) for k in ("PESQ", "STOI", "SNR_dB", "WER")), "Nonfinite quality metrics")
            entry["quality"] = metrics
            entry["mp3_exercised"] = ev._have_ffmpeg()
            if device == "cuda":
                check(entry["mp3_exercised"], "FFmpeg unavailable")
                torch.cuda.synchronize()
                entry["cuda_memory"] = bm.cuda_memory()
            result["references"][stem] = entry
            atomic_json(output / "provisioning_receipt.json", result)
    result.update(status="passed", seconds=time.perf_counter()-started, cuda_memory=bm.cuda_memory())
    atomic_json(output / "provisioning_receipt.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--input", type=Path, default=ROOT / "data/benchmark")
    parser.add_argument("--files", nargs="+", default=["1089_1", "2094_0"])
    parser.add_argument("--heldout", nargs="+", default=list(ev.HELDOUT_VERIFIERS), choices=ev.HELDOUT_VERIFIERS)
    args = parser.parse_args()
    if args.device == "cuda":
        check(set(args.heldout) == set(ev.HELDOUT_VERIFIERS), "CUDA provisioning requires all four verifiers")
        check(ev._have_ffmpeg(), "CUDA provisioning requires FFmpeg")
    provision(args.output, args.device, args.input, args.files, args.heldout)
