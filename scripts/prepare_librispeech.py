"""Reconstruct the archived cohort using upstream LibriSpeech utterance IDs."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
from urllib.request import urlretrieve

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"


def prepare(archive, output, manifest):
    with manifest.open(newline="") as source:
        selection = list(csv.DictReader(source))
    output.mkdir(parents=True, exist_ok=False)
    audio_paths, transcript_paths = {}, {}
    for row in selection:
        stem, uid = row["stem"], row["utterance_id"]
        speaker, chapter, _ = uid.split("-")
        prefix = f"LibriSpeech/test-clean/{speaker}/{chapter}"
        audio_paths[f"{prefix}/{uid}.flac"] = stem
        transcript_paths.setdefault(f"{prefix}/{speaker}-{chapter}.trans.txt", []).append((stem, uid))
    if len(audio_paths) != len(selection) or len({row["stem"] for row in selection}) != len(selection):
        raise ValueError("Duplicate evaluation cohort IDs or stems")
    # Stream the compressed archive once; random seeking within gzip can
    # decompress the entire corpus dozens of times.
    with tarfile.open(archive, "r|gz") as corpus:
        for member in corpus:
            if not member.isfile():
                continue
            if member.name in audio_paths:
                stem = audio_paths[member.name]
                with corpus.extractfile(member) as source:
                    audio, sr = sf.read(BytesIO(source.read()), dtype="float32")
                if sr != 16000 or audio.ndim != 1:
                    raise ValueError(f"Unexpected sample rate or channel count for {stem}")
                sf.write(output / f"{stem}.wav", audio, sr, subtype="FLOAT")
            elif member.name in transcript_paths:
                with corpus.extractfile(member) as source:
                    transcripts = dict(line.split(maxsplit=1) for line in source.read().decode().splitlines())
                for stem, uid in transcript_paths[member.name]:
                    (output / f"{stem}.txt").write_text(transcripts[uid].lower().strip(), encoding="utf-8")
    if any(not (output / f"{row['stem']}.{suffix}").is_file() for row in selection for suffix in ("wav", "txt")):
        raise ValueError("Incomplete evaluation cohort: use the full test-clean archive")
    return len(selection)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, help="local test-clean.tar.gz; otherwise download from OpenSLR")
    ap.add_argument("--output", type=Path, default=ROOT / "data/benchmark")
    args = ap.parse_args()
    manifest = ROOT / "data/benchmark_utterances.csv"
    if args.archive:
        count = prepare(args.archive, args.output, manifest)
    else:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test-clean.tar.gz"
            urlretrieve(URL, path)
            count = prepare(path, args.output, manifest)
    print(f"Prepared {count} utterances in {args.output}")


if __name__ == "__main__":
    main()
