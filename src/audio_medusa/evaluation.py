"""Calibrate speaker verifiers and score cloned speech against matched controls."""

import os
import sys
import re
import math
import shutil
import hashlib
import subprocess
import tempfile
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .models import SmoothPhaseAttacker
from .run_state import sha256
from pathlib import Path
from .training import snr_db, pesq_wb

_WER_MODELS = {}
SEEN_VERIFIERS = ("ecapa", "xvector")
HELDOUT_VERIFIERS = ("wavlm_sv", "resemblyzer")
VERIFIER_REVISIONS = {
    "ecapa": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
    "xvector": "56895a2df401be4150a159f3a1c653f00051d477",
    "wavlm_sv": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
}


# Verifier adapters (same interface as SpeechBrain: encode_batch(wav[1,L]) -> embedding)
class EncoderAdapter:
    def __init__(self, name, fn, differentiable=True):
        self.name, self.fn, self.differentiable = name, fn, differentiable

    def encode_batch(self, wav):
        return self.fn(wav)


def mark_lazy_module_metadata():
    """Avoid importing optional SpeechBrain integrations during Python 3.9 linecache inspection."""
    from speechbrain.utils.importutils import LazyModule

    for module in list(sys.modules.values()):
        if isinstance(module, LazyModule) and "__file__" not in vars(module):
            module.__file__ = None


def load_wavlm_checkpoint(device):
    """Load the pinned WavLM checkpoint strictly, including legacy weight-norm keys."""
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoFeatureExtractor, WavLMForXVector

    snapshot = Path(snapshot_download(repo_id="microsoft/wavlm-base-plus-sv",
                                     revision=VERIFIER_REVISIONS["wavlm_sv"],
                                     allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin",
                                                     "model.safetensors"]))
    feature_extractor = AutoFeatureExtractor.from_pretrained(snapshot)
    model = WavLMForXVector(AutoConfig.from_pretrained(snapshot))
    if (snapshot / "model.safetensors").is_file():
        from safetensors.torch import load_file
        weights = load_file(str(snapshot / "model.safetensors"), device="cpu")
    else:
        weights = torch.load(snapshot / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Transformers/PyTorch changed the weight_norm serialization names.
    # Map the two known suffixes only when the target explicitly expects them.
    expected = set(model.state_dict())
    for key in list(weights):
        for old, new in ((".weight_g", ".parametrizations.weight.original0"),
                         (".weight_v", ".parametrizations.weight.original1"),
                         (".parametrizations.weight.original0", ".weight_g"),
                         (".parametrizations.weight.original1", ".weight_v")):
            if key.endswith(old) and key not in expected:
                candidate = key[:-len(old)] + new
                if candidate in expected:
                    weights[candidate] = weights.pop(key)
                    break
    model.load_state_dict(weights, strict=True)
    model._medusa_checkpoint_hashes = {p.name: sha256(p) for p in snapshot.iterdir()
                                        if p.is_file()}
    return feature_extractor, model.to(device).eval().requires_grad_(False)


def load_speechbrain_verifiers(device):
    try:
        from speechbrain.inference.speaker import SpeakerRecognition
    except (ImportError, ModuleNotFoundError):
        from speechbrain.pretrained import SpeakerRecognition
    mark_lazy_module_metadata()
    from huggingface_hub import snapshot_download

    names = {"ecapa": "spkrec-ecapa-voxceleb", "xvector": "spkrec-xvect-voxceleb"}
    vs = {}
    for name, repo in names.items():
        revision = VERIFIER_REVISIONS[name]
        snapshot = snapshot_download(repo_id=f"speechbrain/{repo}", revision=revision)
        vs[name] = SpeakerRecognition.from_hparams(source=snapshot,
                    savedir=f"pretrained_models/{repo}-{revision[:12]}", run_opts={"device": "cuda:0" if device == "cuda" else device})
        vs[name]._medusa_checkpoint_hashes = {
            str(p.relative_to(snapshot)): sha256(p) for p in Path(snapshot).rglob("*") if p.is_file()}
        mark_lazy_module_metadata()
    for v in vs.values():
        v.eval()
        for p in v.parameters():
            p.requires_grad_(False)
    return vs


def load_heldout_verifiers(device, which=HELDOUT_VERIFIERS):
    """Load exactly the requested held-out verifiers; the runner checks missing names."""
    out = {}
    if "wavlm_sv" in which:
        try:
            fe, m = load_wavlm_checkpoint(device)

            def f(w):
                inp = fe(w.detach().cpu().squeeze().numpy(), sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    return m(**{k: v.to(device) for k, v in inp.items()}).embeddings
            out["wavlm_sv"] = EncoderAdapter("wavlm_sv", f, differentiable=False)
            out["wavlm_sv"]._medusa_checkpoint_hashes = m._medusa_checkpoint_hashes
        except Exception as e:
            print(f"   [held-out] WavLM-SV unavailable: {e}")
            traceback.print_exc()
    if "resemblyzer" in which:
        try:
            from resemblyzer import VoiceEncoder, preprocess_wav
            from importlib.metadata import distribution
            import base64
            import resemblyzer

            dist = distribution("resemblyzer")
            if dist.version != "0.1.4":
                raise ValueError("Expected Resemblyzer 0.1.4")
            weights = Path(resemblyzer.__file__).parent / "pretrained.pt"
            digest = sha256(weights)
            record = next((p for p in dist.files or [] if str(p) == "resemblyzer/pretrained.pt"), None)
            expected = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
            if record is None or record.hash is None or record.hash.mode != "sha256" or record.hash.value != expected:
                raise ValueError("Resemblyzer checkpoint does not match the installed wheel RECORD")
            enc = VoiceEncoder(device=device, weights_fpath=weights)
            state = torch.load(weights, map_location="cpu", weights_only=True)["model_state"]
            # GE2E training checkpoints may include two scalar loss parameters
            # that the inference-only encoder does not define.
            ignored = {}
            for name in ("similarity_weight", "similarity_bias"):
                if name in state and name not in enc.state_dict():
                    value = state.pop(name)
                    if value.numel() != 1:
                        raise ValueError(f"Unexpected non-scalar loss parameter: {name}")
                    ignored[name] = float(value.reshape(-1)[0])
            enc.load_state_dict(state, strict=True)
            enc.eval().requires_grad_(False)

            def f(w):
                wav = preprocess_wav(w.detach().cpu().squeeze().numpy(), source_sr=16000)
                return torch.tensor(enc.embed_utterance(wav)).unsqueeze(0)
            out["resemblyzer"] = EncoderAdapter("resemblyzer", f, differentiable=False)
            out["resemblyzer"]._medusa_checkpoint_hashes = {"pretrained.pt": digest, "distribution_version": dist.version,
                                                                   "ignored_training_scalars": ignored}
        except Exception as e:
            print(f"   [held-out] Resemblyzer unavailable: {e}")
            traceback.print_exc()
    if "titanet" in which:
        try:
            from nemo.collections.asr.models import EncDecSpeakerLabelModel
            tm = EncDecSpeakerLabelModel.from_pretrained("nvidia/speakerverification_en_titanet_large").to(device).eval()

            def f(w):
                w = w.to(device)
                with torch.no_grad():
                    _, emb = tm.forward(input_signal=w, input_signal_length=torch.tensor([w.shape[-1]], device=device))
                return emb
            out["titanet"] = EncoderAdapter("titanet", f, differentiable=False)
        except Exception as e:
            print(f"   [held-out] TitaNet unavailable: {e}")
    return out


# cloner speaker encoders
def _manual_resnet_forward(enc, x):
    """Re-implementation of Coqui ResNetSpeakerEncoder.forward WITHOUT the torch.no_grad() around the front-end."""
    x = enc.torch_spec(x)
    if getattr(enc, "log_input", False):
        x = (x + 1e-6).log()
    x = enc.instancenorm(x).unsqueeze(1)
    x = enc.relu(enc.bn1(enc.conv1(x)))
    x = enc.layer4(enc.layer3(enc.layer2(enc.layer1(x))))
    x = x.reshape(x.size()[0], -1, x.size()[-1])
    w = enc.attention(x)
    if enc.encoder_type == "SAP":
        x = x.permute(0, 2, 1)
        h = torch.tanh(enc.sap_linear(x))
        w = torch.matmul(h, enc.attention).squeeze(dim=2)
        w = F.softmax(w, dim=1).view(x.size(0), x.size(1), 1)
        x = torch.sum(x * w, dim=1)
    else:
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-5))
        x = torch.cat((mu, sg), 1)
    x = enc.fc(x.view(x.size(0), -1))
    return F.normalize(x, p=2, dim=1)


def _make_cloner_adapter(name, enc, device):
    """Returns an adapter if gradients reach the waveform; otherwise None (and says why)."""
    enc.eval().requires_grad_(False)

    def native(w):
        return enc(w.clone().to(device), l2_norm=True)

    def manual(w):
        return _manual_resnet_forward(enc, w.clone().to(device))

    for label, fn in (("native", native), ("manual-frontend", manual)):
        try:
            x = (torch.randn(1, 32000, device=device) * 0.1).requires_grad_(True)
            e = fn(x)
            g, = torch.autograd.grad(e.sum(), x, allow_unused=True)
            if g is None or not torch.isfinite(g).all() or g.abs().sum() == 0:
                continue
            if label == "manual-frontend":          # sanity: must agree with the native path
                with torch.no_grad():
                    ref = native(x.detach())
                if F.cosine_similarity(ref.reshape(-1), e.detach().reshape(-1), dim=0) < 0.98:
                    continue
            print(f"   [cloner-enc] {name}: differentiable via {label} path")
            return EncoderAdapter(name, fn, differentiable=True)
        except Exception as ex:
            print(f"   [cloner-enc] {name}: {label} path failed: {ex}")
    print(f"   [cloner-enc] {name}: NO gradient path -> excluded from the attack ensemble")
    return None


def cloner_encoder_adapters(coqui_cloners, device):
    out = {}
    try:
        xt = coqui_cloners["XTTS"].synthesizer.tts_model.hifigan_decoder.speaker_encoder
        a = _make_cloner_adapter("xtts_enc", xt, device)
        if a:
            out["xtts_enc"] = a
    except Exception as e:
        print(f"   [cloner-enc] XTTS encoder not accessible: {e}")
    try:
        y_synth = getattr(coqui_cloners["YourTTS"], "synthesizer", None)
        yt_sm = getattr(y_synth, "speaker_manager", None) or getattr(getattr(y_synth, "tts_model", None), "speaker_manager", None)
        yt = getattr(yt_sm, "encoder", None)
        if yt is not None:
            a = _make_cloner_adapter("yourtts_enc", yt, device)
            if a:
                out["yourtts_enc"] = a
    except Exception as e:
        print(f"   [cloner-enc] YourTTS encoder not accessible: {e}")
    return out


# Calibration: impostor floor + threshold per encoder, measured on the clean data
def speaker_of(path):
    base = os.path.splitext(os.path.basename(path))[0]
    rx = os.environ.get("MEDUSA_SPK_REGEX")
    if rx:
        m = re.search(rx, base)
        if m:
            return m.group(1)
    return re.split(r"[_\-]", base)[0]


def split_of(speaker, dev_frac=0.3):
    h = int(hashlib.md5(str(speaker).encode()).hexdigest(), 16) % 1000 / 1000.0
    return "dev" if h < dev_frac else "test"


def eer_threshold(gen, imp):
    gen, imp = np.sort(np.asarray(gen, dtype=float)), np.sort(np.asarray(imp, dtype=float))
    if not gen.size or not imp.size or not np.isfinite(gen).all() or not np.isfinite(imp).all():
        raise ValueError("EER requires finite genuine and impostor scores")
    values = np.unique(np.concatenate([gen, imp]))
    thresholds = np.append(values, np.nextafter(values[-1], np.inf))
    far = 1.0 - np.searchsorted(imp, thresholds, side="left") / imp.size
    frr = np.searchsorted(gen, thresholds, side="left") / gen.size
    diff = far - frr
    hi = int(np.searchsorted(-diff, 0.0))
    if diff[hi] == 0.0:
        return float(thresholds[hi]), float(far[hi])
    lo = hi - 1
    frac = diff[lo] / (diff[lo] - diff[hi])
    # A deterministic operating threshold and the interpolated ROC crossing differ at ties.
    threshold = thresholds[lo if frac < 0.5 else hi]
    return float(threshold), float(far[lo] + frac * (far[hi] - far[lo]))


def load_wav(path, device):
    import soundfile as sf
    import torchaudio.functional as AF

    frames, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(frames) or not np.isfinite(frames).all():
        raise ValueError(f"Audio must contain finite samples: {path}")
    mono = torch.from_numpy(frames.mean(axis=1)).unsqueeze(0)
    if sr != 16000:
        mono = AF.resample(mono, sr, 16000)
    return mono.clamp(-1, 1).to(device)


def embed(v, wav):
    with torch.no_grad():
        embedding = v.encode_batch(wav).reshape(-1)
        if not torch.isfinite(embedding).all() or embedding.norm() == 0:
            raise ValueError("Verifier produced invalid embedding")
        return embedding


def calibrate(verifiers, paths, device, scores=None):
    """Per-encoder impostor mean/std (different speakers), genuine pairs (same speaker), EER threshold."""
    spk = [speaker_of(p) for p in paths]
    out = {}
    wavs = [load_wav(p, device) for p in paths]
    for name, v in verifiers.items():
        E = [embed(v, w).cpu() for w in wavs]
        gen, imp = [], []
        for i in range(len(E)):
            for j in range(i + 1, len(E)):
                c = F.cosine_similarity(E[i], E[j], dim=0).item()
                genuine = spk[i] == spk[j]
                (gen if genuine else imp).append(c)
                if scores is not None:
                    scores.append({"Verifier": name, "Ref1": os.path.basename(paths[i]),
                                   "Ref2": os.path.basename(paths[j]), "Genuine": genuine, "Cosine": c})
        if not imp:
            raise ValueError("Calibration requires impostor pairs from different speakers")
        im, isd = float(np.mean(imp)), float(np.std(imp))
        if len(gen) >= 10 and len(imp) >= 10:
            thr, eer = eer_threshold(gen, imp)
            how = "interpolated_eer"
        else:
            thr, eer, how = im + 3 * isd, float('nan'), "imp_mean+3sd (too few genuine pairs)"
        out[name] = {"imp_mean": im, "imp_std": isd, "thr": thr, "eer": eer, "n_gen": len(gen),
                     "n_imp": len(imp), "thr_rule": how}
    return out


# Audio quality metrics
def get_wer_model(size, device):
    import whisper
    if (size, device) not in _WER_MODELS:
        _WER_MODELS[(size, device)] = whisper.load_model(size, device=device)
    return _WER_MODELS[(size, device)]


def transcribe(audio, size="base", device="cpu"):
    a = audio.detach().cpu().squeeze().numpy().astype(np.float32) if torch.is_tensor(audio) else audio
    return get_wer_model(size, device).transcribe(a, language="en", fp16=(device != "cpu")).get("text", "").strip()


def compute_wer(reference, hypothesis):
    norm = lambda s: [w for w in re.sub(r"[^\w\s']", "", str(s).lower()).split() if w]
    r, h = norm(reference), norm(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(len(r) + 1), np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = d[i - 1, j - 1] if r[i - 1] == h[j - 1] else 1 + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
    return float(d[len(r), len(h)]) / len(r)


_UTMOS = {}


def utmos(wav, device):
    """UTMOS22 (optional; NaN if SpeechMOS cannot be loaded)."""
    try:
        if "m" not in _UTMOS:
            _UTMOS["m"] = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
        with torch.no_grad():
            return float(_UTMOS["m"](wav.to(device), 16000).mean().item())
    except Exception:
        return float('nan')


def audio_metrics(orig, prot, device, ref_text=None, wer_model="base", with_wer=True, with_utmos=True):
    """orig/prot: (1,L) tensors on 16 kHz."""
    from pystoi import stoi
    import librosa
    if orig.shape != prot.shape:
        raise ValueError("Quality metrics require identical reference sample counts")
    o, p = orig, prot
    on, pn = o.cpu().squeeze().numpy(), p.cpu().squeeze().numpy()
    mf_o = librosa.feature.mfcc(y=on, sr=16000, n_mfcc=14)[1:]
    mf_p = librosa.feature.mfcc(y=pn, sr=16000, n_mfcc=14)[1:]
    t = min(mf_o.shape[1], mf_p.shape[1])
    mcd = float(np.mean(np.sqrt(2.0 * np.sum((mf_o[:, :t] - mf_p[:, :t]) ** 2, axis=0))))
    try:
        st = float(stoi(on, pn, 16000, extended=False))
    except Exception:
        st = float('nan')
    res = {"PESQ": pesq_wb(on, pn), "STOI": st, "SNR_dB": snr_db(o, p).item(),
           "MCD_Prot": round(mcd, 2)}
    if with_utmos:
        res["UTMOS"] = round(utmos(p, device), 3)
    if with_wer:
        try:
            hyp = transcribe(p, wer_model, device)
            ref = ref_text if ref_text else transcribe(o, wer_model, device)
            res["WER"] = round(compute_wer(ref, hyp), 4)
            res["WER_ref"] = "ground_truth" if ref_text else "asr_of_original"
        except Exception:
            res["WER"] = float('nan')
    return res


# Clone metrics
def encoder_cosines(verifiers, ref_embs, wav):
    out = {}
    for n, v in verifiers.items():
        out[n] = F.cosine_similarity(ref_embs[n].cpu(), embed(v, wav).cpu(), dim=0).item()
    return out


def drop_metrics(cos, baseline, calib, groups):
    """
    cos / baseline: encoder->cosine. Returns per-group means of
      Norm_Drop = (baseline - cos) / (baseline - impostor_mean)  (clipped to [-1, 1.5])
      ASR       = fraction of encoders whose cosine fell below that encoder's verification threshold
    """
    res = {}
    for g, names in groups.items():
        nd, asr, baseline_rejected, newly_rejected = [], [], [], []
        for n in names:
            if n not in cos or n not in baseline or not np.isfinite([cos[n], baseline[n]]).all():
                continue
            imp = calib[n]["imp_mean"]
            gap = baseline[n] - imp
            if gap > 1e-4:
                nd.append(float(np.clip((baseline[n] - cos[n]) / gap, -1.0, 1.5)))
            rejected = cos[n] < calib[n]["thr"]
            base_rejected = baseline[n] < calib[n]["thr"]
            asr.append(float(rejected))
            baseline_rejected.append(float(base_rejected))
            if not base_rejected:
                newly_rejected.append(float(rejected))
        res[f"Norm_Drop_Count_{g}"] = len(nd)
        res[f"Verifier_Count_{g}"] = len(asr)
        if nd:
            res[f"Norm_Drop_{g}"] = float(np.mean(nd))
        if asr:
            res[f"ASR_{g}"] = float(np.mean(asr))
            res[f"Baseline_Rejection_{g}"] = float(np.mean(baseline_rejected))
            res[f"Baseline_Accepted_Count_{g}"] = len(newly_rejected)
            res[f"New_Rejection_Given_Accepted_{g}"] = (float(np.mean(newly_rejected))
                                                       if newly_rejected else float("nan"))
            res[f"Cos_{g}"] = float(np.mean([cos[n] for n in names if n in cos]))
    return res


# Codecs / channels
def _have_ffmpeg():
    return shutil.which("ffmpeg") is not None


def codec_roundtrip(wav, codec="mp3", bitrate_kbps=64, sr=16000):
    """wav (1,L) tensor -> encode+decode -> (1,L). Needs ffmpeg (libmp3lame / libopus)."""
    if not _have_ffmpeg():
        raise RuntimeError("ffmpeg not found; install it for MP3/Opus controls")
    import soundfile as sf
    x = wav.detach().cpu().squeeze().numpy()
    ext, args = {"mp3": ("mp3", ["-c:a", "libmp3lame"]), "opus": ("opus", ["-c:a", "libopus"]),
                 "vorbis": ("ogg", ["-c:a", "libvorbis"])}[codec]
    with tempfile.TemporaryDirectory() as td:
        a, b, c = os.path.join(td, "a.wav"), os.path.join(td, f"b.{ext}"), os.path.join(td, "c.wav")
        sf.write(a, x, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, *args, "-b:a", f"{bitrate_kbps}k", b], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", b, "-ar", str(sr), "-ac", "1", c], check=True)
        y, _ = sf.read(c)
    y = np.asarray(y, dtype=np.float32)[:x.shape[0]]
    if len(y) < x.shape[0]:
        y = np.pad(y, (0, x.shape[0] - len(y)))
    return torch.tensor(y).unsqueeze(0).to(wav.device)


def _gen(seed, device):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def _noise_at(wav, snr, kind, seed):
    g = _gen(seed, wav.device)
    n = torch.randn(wav.shape, generator=g, device=wav.device)
    if kind == "pink":
        import torchaudio.functional as AF
        n = AF.lfilter(n, torch.tensor([1.0, -0.95], device=wav.device), torch.tensor([1.0, 0.0], device=wav.device))
    scale = torch.sqrt(torch.mean(wav ** 2) / (torch.mean(n ** 2) * (10.0 ** (snr / 10.0)) + 1e-12))
    return torch.clamp(wav + scale * n, -1.0, 1.0)


def _random_phase(wav, alpha, seed, mag_jitter=0.0, n_fft=1024, hop=256):
    w = torch.hann_window(n_fft, device=wav.device)
    X = torch.stft(wav.squeeze(0), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=w, center=True, return_complex=True)
    g = _gen(seed, wav.device)
    rp = (torch.rand(X.shape, generator=g, device=wav.device) * 2 - 1) * math.pi
    mag = X.abs()
    if mag_jitter > 0:
        mag = mag * (1.0 + alpha * mag_jitter * (torch.rand(X.shape, generator=g, device=wav.device) * 2 - 1))
    Y = torch.polar(mag.clamp(min=0), X.angle() + alpha * rp)
    return torch.istft(Y, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=w, center=True,
                       length=wav.shape[-1]).unsqueeze(0)


def _random_smooth_phase(wav, alpha, seed, base_phase=0.8, protect_hz=300):
    """Same parametrisation as SmoothPhaseAttacker but RANDOM coarse values (optimisation-free control)."""
    m = SmoothPhaseAttacker(wav.shape[-1], max_phase_ratio=base_phase * alpha, max_mag_ratio=0.0,
                            protect_below_hz=protect_hz).to(wav.device)
    g = _gen(seed, wav.device)
    with torch.no_grad():
        m.coarse_phase.copy_(torch.randn(m.coarse_phase.shape, generator=g, device=wav.device) * 1.5)
        return m(wav, None).detach()


def _bisect(make, target_pesq, lo, hi, increasing, iters=12):
    """Find strength s in [lo,hi] whose output PESQ ~= target. `increasing`: PESQ grows with s."""
    if not math.isfinite(target_pesq):
        raise ValueError("Control matching requires a finite target PESQ")
    candidates = []
    for value in (lo, hi):
        out, pq = make(value)
        if math.isfinite(pq):
            candidates.append((out, pq, value))
    best = min(candidates, key=lambda row: abs(row[1] - target_pesq), default=None)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        out, pq = make(mid)
        if not math.isfinite(pq):
            # There is no reliable direction to move when the quality metric fails.
            break
        if best is None or abs(pq - target_pesq) < abs(best[1] - target_pesq):
            best = (out, pq, mid)
        if abs(pq - target_pesq) < 0.05:
            break
        if (pq < target_pesq) == increasing:
            lo = mid
        else:
            hi = mid
    if best is None:
        raise ValueError("Control did not yield a measurable PESQ")
    return best


CONTROL_FAMILIES = ["Random_Phase", "Random_Smooth_Phase", "White_Noise", "Shaped_Noise", "MP3"]
UNMATCHED_CONTROLS = ["Bandwidth_8k"]


def make_matched_control(family, clean, target_pesq, seed=0):
    """Return (audio, achieved_pesq, strength_desc) with PESQ matched to the optimised output."""
    pq = lambda y: pesq_wb(clean, y)
    if family == "Random_Phase":
        r = _bisect(lambda a: (lambda y: (y, pq(y)))(_random_phase(clean, a, seed)), target_pesq, 0.0, 1.0, increasing=False)
    elif family == "Random_Smooth_Phase":
        r = _bisect(lambda a: (lambda y: (y, pq(y)))(_random_smooth_phase(clean, a, seed)), target_pesq, 0.0, 1.0, increasing=False)
    elif family in ("White_Noise", "Shaped_Noise"):
        kind = "white" if family == "White_Noise" else "pink"
        r = _bisect(lambda s: (lambda y: (y, pq(y)))(_noise_at(clean, s, kind, seed)), target_pesq, -5.0, 50.0, increasing=True)
    elif family == "MP3":
        best = None
        for br in (8, 16, 24, 32, 48, 64, 96, 128):
            try:
                y = codec_roundtrip(clean, "mp3", br)
            except Exception as e:
                raise RuntimeError(f"MP3 control unavailable: {e}")
            q = pq(y)
            if math.isfinite(q) and (best is None or abs(q - target_pesq) < abs(best[1] - target_pesq)):
                best = (y, q, br)
        if best is None:
            raise ValueError("No tested MP3 bitrate yielded a measurable PESQ")
        r = best
    elif family == "Bandwidth_8k":
        import torchaudio.transforms as T
        down, up = T.Resample(16000, 8000).to(clean.device), T.Resample(8000, 16000).to(clean.device)
        y = up(down(clean))[..., :clean.shape[-1]]
        r = (y, pq(y), 8000)
    else:
        raise ValueError(family)
    return r


# channels for robustness
_DF = {}


def _deepfilter(wav, device):
    try:
        from df.enhance import enhance, init_df
        if "m" not in _DF:
            _DF["m"] = init_df()
        model, df_state, _ = _DF["m"]
        import torchaudio.functional as AF
        x48 = AF.resample(wav.cpu(), 16000, df_state.sr())
        y = enhance(model, df_state, x48)
        return AF.resample(y, df_state.sr(), 16000)[..., :wav.shape[-1]].to(device)
    except Exception as e:
        raise RuntimeError(f"DeepFilterNet unavailable: {e}")


def _spectral_gate(wav):
    n_fft, hop = 512, 128
    w = torch.hann_window(n_fft, device=wav.device)
    Y = torch.stft(wav.squeeze(0), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=w, center=True, return_complex=True)
    mag, ph = Y.abs(), Y.angle()
    fe = torch.mean(mag ** 2, dim=0)
    idx = torch.topk(fe, k=max(1, int(fe.shape[-1] * 0.10)), largest=False).indices
    noise = torch.mean(mag[:, idx], dim=-1, keepdim=True)
    clean = torch.maximum(mag - 1.2 * noise, 0.05 * mag)
    return torch.istft(torch.polar(clean, ph), n_fft=n_fft, hop_length=hop, win_length=n_fft, window=w, center=True,
                       length=wav.shape[-1]).unsqueeze(0)


def _bandlimit(wav, sr_low=8000):
    import torchaudio.transforms as T
    down, up = T.Resample(16000, sr_low).to(wav.device), T.Resample(sr_low, 16000).to(wav.device)
    return up(down(wav))[..., :wav.shape[-1]]


CHANNELS = ["Clean", "MP3_128k", "MP3_64k", "Opus_24k", "Opus_12k", "Bandwidth_8k", "Noise_30dB", "Noise_20dB",
            "Spectral_Gate", "DeepFilterNet", "Adaptive_Purify"]


def apply_channel(wav, channel, seed=0):
    if channel == "Clean":
        return wav
    if channel.startswith("MP3_"):
        return codec_roundtrip(wav, "mp3", int(channel[4:-1]))
    if channel.startswith("Opus_"):
        return codec_roundtrip(wav, "opus", int(channel[5:-1]))
    if channel == "Bandwidth_8k":
        return _bandlimit(wav)
    if channel.startswith("Noise_"):
        return _noise_at(wav, float(channel[6:-2]), "white", seed)
    if channel == "Spectral_Gate":
        return _spectral_gate(wav)
    if channel == "DeepFilterNet":
        return _deepfilter(wav, wav.device)
    if channel == "Adaptive_Purify":
        # Fixed channel chain; missing dependencies must be recorded as failures.
        y = codec_roundtrip(_bandlimit(_spectral_gate(wav)), "mp3", 64)
        return _deepfilter(y, wav.device)
    raise ValueError(channel)


# Statistics
def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray([x for x in values if x == x], dtype=float)
    if len(v) == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def per_speaker(df, cols):
    """Average over utterances/texts/seeds/cloners within speaker so speakers are the unit of analysis."""
    cols = [c for c in cols if c in df.columns]
    return df.groupby(["Condition", "Speaker", "Split"], as_index=False)[cols].mean(numeric_only=True)


def summarize(df, cols, split=None):
    d = df if split is None else df[df["Split"] == split]
    ps = per_speaker(d, cols)
    rows = []
    for cond, g in ps.groupby("Condition"):
        row = {"Condition": cond, "n_speakers": g["Speaker"].nunique()}
        for c in cols:
            if c in g.columns:
                m, lo, hi = bootstrap_ci(g[c].values)
                row[c] = m
                row[c + "_n_speakers"] = int(np.isfinite(g[c]).sum())
                row[c + "_lo"], row[c + "_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_vs_control(df, method, control, metric, split=None):
    d = df if split is None else df[df["Split"] == split]
    keys = [k for k in ("Speaker", "File", "Seed", "Cloner", "Text") if k in d]
    a = d[d.Condition == method][keys + [metric]]
    b = d[d.Condition == control][keys + [metric]]
    paired = a.merge(b, on=keys, suffixes=("_method", "_control"), validate="one_to_one")
    diff = (paired[metric + "_method"] - paired[metric + "_control"]).groupby(paired.Speaker).mean().dropna().values
    if len(diff) < 3:
        return None
    m, lo, hi = bootstrap_ci(diff)
    p = float('nan')
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    except Exception:
        pass
    return {"method": method, "control": control, "metric": metric, "n": len(diff), "mean_diff": m, "ci_lo": lo,
            "ci_hi": hi, "wilcoxon_p": p, "method_better_significant": bool(lo > 0)}


# Pareto + plots
def pareto_frontier(df, quality="PESQ", defense="Norm_Drop_heldout"):
    if df.empty or quality not in df or defense not in df:
        return df.iloc[0:0], {}
    d = df.dropna(subset=[quality, defense]).sort_values([quality, defense], ascending=[False, False])
    rows, best = [], -float('inf')
    for _, r in d.iterrows():
        if r[defense] > best:
            rows.append(r)
            best = r[defense]
    knees = {}
    for q in (3.0, 2.5):
        k = d[d[quality] >= q].sort_values(defense, ascending=False).head(1)
        knees[f"knee_{quality}>={q}"] = k.to_dict("records")[0] if len(k) else None
    return pd.DataFrame(rows), knees


def plot_pareto(summary, family_of, outdir, defense="Norm_Drop_heldout"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    s = summary.copy()
    s["family"] = s["Condition"].map(family_of)
    for xq, fname in (("PESQ", "pareto_pesq.png"), ("SNR_dB", "pareto_snr.png"), ("STOI", "defense_vs_stoi.png")):
        if xq not in s or defense not in s:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        for fam, g in s.groupby("family"):
            g = g.dropna(subset=[xq, defense]).sort_values(xq)
            if g.empty:
                continue
            ax.errorbar(g[xq], g[defense], yerr=[g[defense] - g[defense + "_lo"], g[defense + "_hi"] - g[defense]],
                        marker="o", capsize=2, label=fam, linestyle="-" if not str(fam).startswith("control") else "--")
        ax.set_xlabel(xq + (" (higher = better quality)" if xq != "SNR_dB" else " (dB)"))
        ax.set_ylabel(defense + "  (95% CI over speakers)")
        ax.axhline(0, color="gray", lw=0.5)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, fname), dpi=150)
        plt.close(fig)


# Listening-test package: randomised, blind MUSHRA-style form
def make_listening_test(items, outdir, seed=0):
    """items: list of dicts {speaker, condition, path}. Writes blinded copies, key.csv and a self-contained form."""
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    rows, html = [], []
    for k, i in enumerate(order):
        it = items[int(i)]
        code = f"clip_{k:03d}"
        dst = os.path.join(outdir, code + ".wav")
        shutil.copy(it["path"], dst)
        rows.append({"code": code, "speaker": it["speaker"], "condition": it["condition"]})
        html.append(f'<div><b>{code}</b> <audio controls src="{code}.wav"></audio> '
                    f'<input type="range" min="0" max="100" value="50" id="{code}"> '
                    f'<span id="{code}_v">50</span></div>')
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "KEY_do_not_show_listeners.csv"), index=False)
    codes = [r["code"] for r in rows]
    page = ("<html><body><h3>Rate overall speech quality (0 = bad, 100 = transparent)</h3>"
            + "\n".join(html) +
            "<br><button onclick=\"dl()\">Download my ratings</button><script>"
            f"const codes={codes};codes.forEach(c=>{{const e=document.getElementById(c);"
            "e.oninput=()=>document.getElementById(c+'_v').innerText=e.value}});"
            "function dl(){let t='code,rating\\n';codes.forEach(c=>{t+=c+','+document.getElementById(c).value+'\\n'});"
            "const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t]));a.download='ratings.csv';a.click()}"
            "</script></body></html>")
    with open(os.path.join(outdir, "index.html"), "w") as f:
        f.write(page)
    return outdir
