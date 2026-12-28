"""Fingerprint the actual files passed to Coqui inference, including HF symlinks."""
from pathlib import Path

from .run_state import sha256


def coqui_checkpoint_identity(name, instance):
    synth = instance.synthesizer
    # Coqui 0.28 exposes the actual checkpoint/config paths on Synthesizer.
    # Legacy TTS 0.22 passes XTTS a model directory and does not retain it there;
    # the instance-local download receipt records the precise directory.
    receipt = getattr(instance, "_medusa_download_receipt", None)
    checkpoint = getattr(synth, "tts_checkpoint", None)
    config = getattr(synth, "tts_config_path", None)
    if receipt and len(receipt) == 5 and receipt[4]:
        checkpoint = receipt[4]
    elif not checkpoint and receipt:
        checkpoint = receipt[0]
    if not config and receipt:
        config = receipt[1]
    if not checkpoint:
        raise RuntimeError(f"{name}: no checkpoint path supplied to synthesizer")
    checkpoint = Path(checkpoint)
    root = checkpoint if checkpoint.is_dir() else checkpoint.parent
    # Keep the lexical snapshot directory (resolve() on a symlink would jump to
    # HF's blobs directory and lose sibling config/tokenizer assets).
    if checkpoint.is_dir():
        if name != "XTTS":
            raise RuntimeError(f"{name}: unexpected directory checkpoint")
        checkpoint = root / "model.pth"
    config = Path(config) if config else root / "config.json"
    roles = {"model": checkpoint, "config": config}
    if name == "XTTS":
        vocab = root / "vocab.json"
        if not vocab.is_file():
            vocab = Path(synth.tts_model.config.model_args.tokenizer_file)
        roles["tokenizer"] = vocab
        roles["speakers"] = root / "speakers_xtts.pth"
    elif name == "YourTTS":
        # Modern and legacy synthesizers store the encoder file/config actually
        # passed to SpeakerManager.init_encoder. Both must exist.
        for role, attr in (("encoder", "encoder_checkpoint"), ("encoder_config", "encoder_config")):
            value = getattr(synth, attr, None)
            if not value:
                raise RuntimeError(f"{name}: loaded speaker encoder has no {attr} path")
            roles[role] = Path(value)
        args = synth.tts_model.config.model_args
        for attr in ("d_vector_file", "speakers_file", "language_ids_file"):
            value = getattr(args, attr, None)
            if value:
                paths = value if isinstance(value, (list, tuple)) else [value]
                for i, path in enumerate(paths):
                    roles[f"{attr}:{i}"] = Path(path)
        for filename in ("speakers.json", "language_ids.json"):
            if (root / filename).is_file():
                roles[filename] = root / filename
    for role, attr in (("vocoder", "vocoder_checkpoint"), ("vocoder_config", "vocoder_config")):
        value = getattr(synth, attr, None)
        if value:
            roles[role] = Path(value)
    hashes = {}
    role_names = {}
    for role, path in roles.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"{name}: required loaded {role} file missing or empty: {path.name}")
        key = path.name
        digest = sha256(path)
        if key in hashes and hashes[key] != digest:
            raise RuntimeError(f"{name}: ambiguous checkpoint basename {key}")
        hashes[key] = digest
        role_names[role] = key
    revision = None
    if "snapshots" in root.parts:
        index = root.parts.index("snapshots")
        if index + 1 < len(root.parts):
            revision = root.parts[index + 1]
    return hashes, {"roles": role_names, "snapshot_revision": revision}
