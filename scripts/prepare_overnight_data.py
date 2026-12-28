"""Acquire and verify fixed cohorts from OpenSLR with atomic stage publication."""
import csv
from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

import soundfile as sf

from audio_medusa import evaluation as ev
from audio_medusa.run_state import sha256, atomic_json
from prepare_librispeech import prepare as prepare_benchmark
from prepare_calibration import prepare as prepare_calibration

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "test-clean.tar.gz": "32fa31d27d2e1cad72775fee3f4849a9",
    "dev-clean.tar.gz": "42e2234ba48799c1f50f24a7926300a1",
}


def acquire_once(name, target):
    expected = ARCHIVES[name]
    digest = hashlib.md5()
    temporary = target.with_suffix(".partial")
    with urlopen(f"https://www.openslr.org/resources/12/{name}", timeout=120) as source, temporary.open("wb") as out:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"OpenSLR checksum mismatch for {name}: expected {expected}, observed {digest.hexdigest()}")
    temporary.replace(target)
    return {"md5": expected, "sha256": sha256(target)}


def acquire(name, target):
    for attempt in range(3):
        try:
            return acquire_once(name, target)
        except (OSError, TimeoutError) as error:
            if attempt == 2:
                raise
            print(f"Transient download error for {name}: {error}; retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("Unreachable archive download state")


def inspect_cohort(directory, expected_stems):
    if {p.stem for p in directory.glob("*.wav")} != set(expected_stems):
        raise ValueError(f"Incomplete or unexpected cohort: {directory.name}")
    result = {}
    for stem in sorted(expected_stems):
        wav = directory / f"{stem}.wav"
        text = wav.with_suffix(".txt")
        info = sf.info(wav)
        if info.samplerate != 16000 or info.channels != 1 or not 0 < info.duration <= 30 or not text.read_text().strip():
            raise ValueError(f"Invalid full-utterance data: {stem}")
        result[stem] = {"speaker": ev.speaker_of(wav), "samples": info.frames, "seconds": info.duration,
                        "wav_sha256": sha256(wav), "transcript_sha256": sha256(text)}
    return result


def main():
    output = ROOT / "data"
    with tempfile.TemporaryDirectory(prefix="medusa-data-", dir=ROOT) as temporary:
        temp = Path(temporary)
        hashes = {name: acquire(name, temp / name) for name in ARCHIVES}
        benchmark = temp / "benchmark"
        calibration = temp / "calibration"
        prepare_benchmark(temp / "test-clean.tar.gz", benchmark, output / "benchmark_utterances.csv")
        prepare_calibration(temp / "dev-clean.tar.gz", calibration)
        with (output / "benchmark_utterances.csv").open() as source:
            evaluation = list(csv.DictReader(source))
        with (calibration / "selection.csv").open() as source:
            selected = list(csv.DictReader(source))
        main = inspect_cohort(benchmark, [r["stem"] for r in evaluation])
        cal = inspect_cohort(calibration, [r["utterance_id"] for r in selected])
        with (output / "historical_reference_lengths.csv").open() as source:
            lengths = {r["File"]: int(r["Source_Samples"]) for r in csv.DictReader(source)}
        if any(main[k]["samples"] != lengths[k] for k in main):
            raise ValueError("Cohort sample counts differ from audited source recordings")
        ec = Counter(r["speaker"] for r in main.values())
        cc = Counter(r["speaker"] for r in cal.values())
        if len(ec) != 30 or len(cc) != 30 or set(ec) & set(cc) or set(ec.values()) != {2} or set(cc.values()) != {2}:
            raise ValueError("Calibration/evaluation speakers or utterance counts are invalid")
        splits = Counter(ev.split_of(s) for s in ec)
        if splits != {"dev": 10, "test": 20}:
            raise ValueError("Prespecified speaker split changed")
        for location in (output / "benchmark", output / "calibration"):
            if location.exists():
                raise FileExistsError(f"Fresh data preparation requires absent {location.name}")
        benchmark.rename(output / "benchmark")
        calibration.rename(output / "calibration")
        atomic_json(output / "overnight_data_identity.json", {"archives": hashes, "benchmark": main,
                    "calibration": cal, "splits": dict(splits), "status": "verified"})
    print("Verified exact benchmark and independent calibration cohorts.")


if __name__ == "__main__":
    main()
