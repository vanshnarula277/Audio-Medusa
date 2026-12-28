"""Check one model's synthesis path using a permitted reference recording."""
import argparse
from pathlib import Path

import soundfile as sf

from audio_medusa import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=benchmark.COQUI_MODELS, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.reference.is_file() or args.output.exists() or args.output.suffix.lower() != ".wav":
        parser.error("Provide an existing reference and a fresh output WAV path.")
    benchmark.DEVICE = benchmark.resolve_device(args.device)
    model = benchmark.load_coqui([args.model]).get(args.model)
    if model is None:
        raise SystemExit("Model did not load. Check the diagnostic above.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    benchmark.seed_everything(42)
    benchmark.clone_to_file(benchmark.CoquiCloner(args.model, model), "This is a short research test.",
                            args.reference, args.output)
    info = sf.info(args.output)
    print(f"{args.model} wrote {info.frames} frames at {info.samplerate} Hz on {args.device}")


if __name__ == "__main__":
    main()
