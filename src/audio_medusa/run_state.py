"""Durable run identity, incremental status and artifact-verified job reuse."""
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import fcntl


def sha256(path):
    with Path(path).open("rb") as source:
        return _stream_hash(source)


def _stream_hash(source):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean_json(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


class RunState:
    def __init__(self, directory, plan, resume=False):
        self.directory = Path(directory)
        self.plan = clean_json(plan)
        self.path = self.directory / "run_manifest.json"
        self.jobs_path = self.directory / "jobs.jsonl"
        self.jobs = {}
        self.manifest = dict(self.plan)
        if not resume:
            self.directory.mkdir(parents=True, exist_ok=False)
        self.lock = (self.directory / ".run.lock").open("a")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._initialize(resume)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.lock.close()

    def _initialize(self, resume):
        if resume:
            previous = json.loads((self.directory / "run_plan.json").read_text())
            if previous != self.plan:
                raise ValueError("Resume requires identical input, source, software, configuration and model selections.")
            if self.jobs_path.exists():
                # A killed process can leave a partial last line. Keep all complete records.
                with self.jobs_path.open("rb+") as stream:
                    while True:
                        position = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        if not line.endswith(b"\n"):
                            stream.seek(position)
                            stream.truncate()
                            break
                        record = json.loads(line)
                        self.jobs[record["job"]] = record
        else:
            atomic_json(self.directory / "run_plan.json", self.plan)
        self.update("initializing", "running")

    def update(self, stage, status="running", **updates):
        self.manifest.update(updates, stage=stage, status=status,
                             jobs_by_status=dict(Counter(record["status"] for record in self.jobs.values())))
        atomic_json(self.path, self.manifest)

    def reusable(self, job, path, dependency):
        record = self.jobs.get(job, {})
        path = Path(path)
        return (record.get("status") == "success" and record.get("dependency") == dependency
                and path.is_file() and record.get("sha256") == sha256(path))

    def record(self, job, stage, status, *, path=None, dependency=None, info=None, error=None):
        record = {"job": job, "stage": stage, "status": status, "dependency": dependency,
                  "info": info or {}, "error": error}
        if path is not None and status == "success":
            record["artifact"] = str(Path(path).relative_to(self.directory))
            record["sha256"] = sha256(path)
        self.jobs[job] = clean_json(record)
        with self.jobs_path.open("a") as stream:
            stream.write(json.dumps(self.jobs[job], allow_nan=False) + "\n")
        return self.jobs[job]
