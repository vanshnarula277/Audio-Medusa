"""Validate and materialize an intact or Kaggle-extracted project bundle."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

MANIFEST = "DEPLOYMENT_SHA256.json"
ZIP_NAME = "Audio_Medusa_RC13_Deployment.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_relative(value):
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or value == MANIFEST:
        raise ValueError(f"Unsafe manifest member: {value}")
    return p


def copy_verified(raw, read, destination, expected_digest):
    if digest(raw) != expected_digest:
        raise ValueError("Deployment manifest fingerprint mismatch")
    manifest = json.loads(raw)
    files = manifest["files"]
    if not files or "pyproject.toml" not in files or "scripts/overnight_runner.py" not in files:
        raise ValueError("Deployment manifest omits required execution files")
    if destination.exists():
        raise FileExistsError(f"Fresh release installation requires absent destination: {destination}")
    # Verify all payloads first; the package is lightweight.
    verified = {}
    for name, expected in files.items():
        safe_relative(name)
        content = read(name)
        if digest(content) != expected:
            raise ValueError(f"Deployment file fingerprint mismatch: {name}")
        verified[name] = content
    destination.mkdir(parents=True)
    for name, content in verified.items():
        target = destination / safe_relative(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (destination / MANIFEST).write_bytes(raw)
    return len(files)


def materialize(input_root, destination, expected_digest):
    input_root, destination = Path(input_root), Path(destination)
    for manifest in sorted(input_root.rglob(MANIFEST)):
        raw = manifest.read_bytes()
        if digest(raw) == expected_digest:
            return copy_verified(raw, lambda name: (manifest.parent / safe_relative(name)).read_bytes(),
                                 destination, expected_digest)
    for archive in sorted(input_root.rglob(ZIP_NAME)):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if PurePosixPath(member).name != MANIFEST:
                    continue
                raw = z.read(member)
                if digest(raw) != expected_digest:
                    continue
                prefix = str(PurePosixPath(member).parent)
                prefix = "" if prefix == "." else prefix + "/"
                return copy_verified(raw, lambda name: z.read(prefix + str(safe_relative(name))),
                                     destination, expected_digest)
    raise FileNotFoundError("No attached ZIP or extracted directory matches the approved deployment manifest")
