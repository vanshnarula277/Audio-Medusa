"""Prepare a deterministic independent LibriSpeech dev-clean calibration cohort."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
from urllib.request import urlretrieve

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"


def prepare(archive, output, speakers=30, utterances=2):
    with (ROOT / "data/benchmark_utterances.csv").open(newline="") as source:
        excluded = {r["utterance_id"].split("-")[0] for r in csv.DictReader(source)}
    output.mkdir(parents=True, exist_ok=False)
    candidates, transcripts = {}, {}
    # Stream once and retain the first two eligible members in lexical order
    # per speaker. This gives exactly the old sorted-member selection even
    # when archive order differs, without repeatedly seeking backwards in gzip.
    with tarfile.open(archive, "r|gz") as corpus:
        for member in corpus:
            if not member.isfile() or not member.name.startswith("LibriSpeech/dev-clean/"):
                continue
            path = Path(member.name)
            if member.name.endswith(".trans.txt"):
                with corpus.extractfile(member) as stream:
                    transcripts[str(path.parent)] = dict(line.split(maxsplit=1) for line in stream.read().decode().splitlines())
            elif member.name.endswith(".flac"):
                uid = path.stem
                speaker, _, _ = uid.split("-")
                if speaker in excluded:
                    continue
                group = candidates.setdefault(speaker, [])
                if len(group) == utterances and member.name >= group[-1][0]:
                    continue
                with corpus.extractfile(member) as stream:
                    audio, sr = sf.read(BytesIO(stream.read()), dtype="float32")
                if sr != 16000 or audio.ndim != 1 or not 3 <= len(audio) / sr <= 15:
                    continue
                group.append((member.name, uid, audio, sr))
                group.sort(key=lambda item: item[0])
                del group[utterances:]
    selected = {}
    for speaker, group in sorted(candidates.items()):
        if len(group) != utterances:
            continue
        selected[speaker] = []
        for member_name, uid, audio, sr in group:
            transcript = transcripts[str(Path(member_name).parent)][uid].lower().strip()
            sf.write(output / f"{uid}.wav", audio, sr, subtype="FLOAT")
            (output / f"{uid}.txt").write_text(transcript)
            selected[speaker].append(uid)
        if len(selected) == speakers:
            break
    if len(selected) != speakers or any(len(ids) != utterances for ids in selected.values()):
        raise RuntimeError("Incomplete independent calibration cohort. Use the full dev-clean archive.")
    with (output / "selection.csv").open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["speaker", "utterance_id"])
        writer.writerows((speaker, uid) for speaker, ids in selected.items() for uid in ids)
    print(f"Prepared {speakers * utterances} full utterances from {speakers} independent calibration speakers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/calibration")
    parser.add_argument("--speakers", type=int, default=30)
    parser.add_argument("--utterances", type=int, default=2)
    args = parser.parse_args()
    if args.archive:
        prepare(args.archive, args.output, args.speakers, args.utterances)
    else:
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "dev-clean.tar.gz"
            urlretrieve(URL, archive)
            prepare(archive, args.output, args.speakers, args.utterances)


if __name__ == "__main__":
    main()
