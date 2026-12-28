"""Optimize a reference waveform and select a checkpoint under speech-quality constraints."""

import math
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .models import (SR, AdaptiveSourceFilterModule, HybridAttacker, DeltaOnlyAttacker,
                           PhaseMagAttacker, SmoothPhaseAttacker, DifferentiableAugmentations)

CODE_VERSION = "release-1.3-rc1"
RMS_TYPES = {"hybrid", "delta_only", "phase_mag", "phase_mag_hybrid", "smooth_phase_mag", "smooth_phase"}


def initialize_optimizer_runtime():
    """Initialize PyTorch's optimizer internals before importing SpeechBrain's lazy integrations."""
    optim.Adam([torch.nn.Parameter(torch.zeros(()))])


def snr_db(clean, noisy):
    noise = noisy - clean
    return 10.0 * torch.log10((torch.sum(clean ** 2) + 1e-10) / (torch.sum(noise ** 2) + 1e-10))


def run_model(model, model_type, x, rms):
    return model(x, rms) if model_type in RMS_TYPES else model(x)


def cfg_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True, default=str) + CODE_VERSION
    return hashlib.md5(blob.encode()).hexdigest()[:8]


def pesq_wb(ref, deg, sr=16000):
    """Wide-band PESQ on 1D tensors/arrays; returns float('nan') if it cannot be computed."""
    try:
        from pesq import pesq
        r = ref.detach().cpu().squeeze().numpy() if torch.is_tensor(ref) else np.asarray(ref)
        d = deg.detach().cpu().squeeze().numpy() if torch.is_tensor(deg) else np.asarray(deg)
        n = min(len(r), len(d))
        return float(pesq(sr, np.clip(r[:n], -1, 1), np.clip(d[:n], -1, 1), 'wb'))
    except Exception:
        return float('nan')


# Attack losses
def cosine_embed_loss(original, perturbed, verifiers, embs_orig):
    """Mean cosine similarity (legacy, unbounded direction: pushes toward -1)."""
    total = 0.0
    for n, v in verifiers.items():
        e = v.encode_batch(perturbed)
        total = total + F.cosine_similarity(embs_orig[n].reshape(-1), e.reshape(-1), dim=0)
    return total / max(1, len(verifiers))


def cosine_hinge_loss(original, perturbed, verifiers, embs_orig, taus):
    """
    Penalise similarity only while it exceeds tau[encoder] (measured impostor level + margin).
    Once every encoder is below its target the loss is exactly zero, so quality terms take over.
    """
    total = 0.0
    for n, v in verifiers.items():
        e = v.encode_batch(perturbed)
        sim = F.cosine_similarity(embs_orig[n].reshape(-1), e.reshape(-1), dim=0)
        tau = taus[n] if isinstance(taus, dict) else float(taus)
        total = total + F.relu(sim - tau)
    return total / max(1, len(verifiers))


def mcd_attack_loss(original, perturbed, mfcc_transform):
    """LEGACY: unbounded negative reward -> larger distortion is always better."""
    diff = mfcc_transform(original)[:, 1:14, :] - mfcc_transform(perturbed)[:, 1:14, :]
    return -torch.mean(torch.sqrt(2.0 * torch.sum(diff ** 2, dim=1) + 1e-8))


def mcd_hinge_attack_loss(original, perturbed, mfcc_transform, target_mcd=8.0):
    diff = mfcc_transform(original)[:, 1:14, :] - mfcc_transform(perturbed)[:, 1:14, :]
    mcd = torch.mean(torch.sqrt(2.0 * torch.sum(diff ** 2, dim=1) + 1e-8))
    return F.relu(target_mcd - mcd)


def delta_mfcc_attack_loss(original, perturbed, mfcc_transform):
    """LEGACY (unbounded)."""
    mo = mfcc_transform(original)[:, 1:14, :]
    mp = mfcc_transform(perturbed)[:, 1:14, :]
    do_, dp_ = mo[:, :, 2:] - mo[:, :, :-2], mp[:, :, 2:] - mp[:, :, :-2]
    ddo, ddp = do_[:, :, 2:] - do_[:, :, :-2], dp_[:, :, 2:] - dp_[:, :, :-2]
    return -torch.mean((do_ - dp_) ** 2) - 0.5 * torch.mean((ddo - ddp) ** 2)


def ltas_divergence_loss(original, perturbed, n_fft=2048):
    """LEGACY (unbounded)."""
    w = torch.hann_window(n_fft).to(original.device)
    so = torch.stft(original, n_fft=n_fft, hop_length=512, return_complex=True, window=w)
    sp = torch.stft(perturbed, n_fft=n_fft, hop_length=512, return_complex=True, window=w)
    lo = torch.mean(torch.log(torch.abs(so) + 1e-8), dim=-1)
    lp = torch.mean(torch.log(torch.abs(sp) + 1e-8), dim=-1)
    l2 = -torch.mean((lo - lp) ** 2)
    loc, lpc = lo - lo.mean(dim=-1, keepdim=True), lp - lp.mean(dim=-1, keepdim=True)
    corr = torch.sum(loc * lpc, dim=-1) / (torch.norm(loc, dim=-1) * torch.norm(lpc, dim=-1) + 1e-8)
    return l2 + torch.mean(corr)


# Quality losses
def multi_resolution_mel_loss(original, perturbed, mel_transforms):
    if not mel_transforms:
        return torch.zeros((), device=original.device)
    total = 0.0
    for mt in mel_transforms:
        total = total + F.l1_loss(torch.log(mt(perturbed) + 1e-7), torch.log(mt(original) + 1e-7))
    return total / len(mel_transforms)


def temporal_envelope_loss(original, perturbed, frame_size=320):
    of, pf = original.unfold(-1, frame_size, frame_size // 2), perturbed.unfold(-1, frame_size, frame_size // 2)
    return F.mse_loss(torch.sqrt(torch.mean(pf ** 2, dim=-1) + 1e-8), torch.sqrt(torch.mean(of ** 2, dim=-1) + 1e-8))


def waveform_snr_loss(original, perturbed, target_snr_db=25.0):
    return F.relu(target_snr_db - snr_db(original, perturbed))


def smoothness_loss(delta):
    d2 = delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]
    return torch.mean(d2 ** 2)


def spectral_convergence_loss(original, perturbed, n_fft=1024):
    w = torch.hann_window(n_fft).to(original.device)
    mo = torch.abs(torch.stft(original, n_fft=n_fft, hop_length=256, return_complex=True, window=w))
    mp = torch.abs(torch.stft(perturbed, n_fft=n_fft, hop_length=256, return_complex=True, window=w))
    return torch.norm(mo - mp) / (torch.norm(mo) + 1e-8)


def subband_preserve_loss(original, perturbed, sr=16000, protect_below_hz=3500, n_fft=1024, hop_length=256):
    w = torch.hann_window(n_fft).to(original.device)
    kw = dict(n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=w, center=True,
              pad_mode='reflect', return_complex=True)
    so, sp = torch.stft(original.squeeze(0), **kw), torch.stft(perturbed.squeeze(0), **kw)
    pb = min(int(protect_below_hz * n_fft / sr), so.shape[0] - 1)
    return torch.mean(torch.abs(torch.log(sp[:pb].abs() + 1e-8) - torch.log(so[:pb].abs() + 1e-8)))


# psychoacoustic masking (legacy PSY configs)
def _hz_to_bark(f):
    return 13.0 * torch.atan(0.00076 * f) + 3.5 * torch.atan((f / 7500.0) ** 2)


_ATH_CACHE = None
_BARK_CACHE = None


def _absolute_threshold_hearing(n_fft, sr, device):
    global _ATH_CACHE
    if _ATH_CACHE is not None and _ATH_CACHE[0] == (n_fft, sr):
        return _ATH_CACHE[1].to(device)
    f = torch.clamp(torch.linspace(0, sr / 2, n_fft // 2 + 1), min=50.0)
    ath_db = 3.64 * (f / 1000.0) ** (-0.8) - 6.5 * torch.exp(-0.6 * (f / 1000.0 - 3.3) ** 2) + 1e-3 * (f / 1000.0) ** 4
    lin = 10.0 ** (ath_db / 20.0) * 1e-4
    _ATH_CACHE = ((n_fft, sr), lin)
    return lin.to(device)


def _bark_spreading_matrix(n_fft, sr, device):
    global _BARK_CACHE
    if _BARK_CACHE is not None and _BARK_CACHE[0] == (n_fft, sr):
        return _BARK_CACHE[1].to(device)
    bark = _hz_to_bark(torch.linspace(0, sr / 2, n_fft // 2 + 1))
    dz = bark.unsqueeze(0) - bark.unsqueeze(1)
    spread_db = torch.clamp(torch.where(dz >= 0, -17.0 * dz, 26.0 * dz), min=-60.0)
    spread = 10.0 ** (spread_db / 20.0)
    _BARK_CACHE = ((n_fft, sr), spread)
    return spread.to(device)


def compute_psychoacoustic_mask(waveform, n_fft=1024, hop_length=256, sr=16000):
    device = waveform.device
    w = torch.hann_window(n_fft, device=device)
    mag = torch.stft(waveform.squeeze(0), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=w,
                     center=True, pad_mode='reflect', return_complex=True).abs()
    thr = torch.matmul(_bark_spreading_matrix(n_fft, sr, device), mag) * 0.1
    ath = _absolute_threshold_hearing(n_fft, sr, device).unsqueeze(-1)
    return torch.maximum(thr, ath.expand_as(thr)).unsqueeze(0)


def psychoacoustic_mask_loss(original, perturbed, n_fft=1024, hop_length=256, sr=16000):
    device = original.device
    w = torch.hann_window(n_fft, device=device)
    noise = perturbed - original.detach()
    nm = torch.stft(noise.squeeze(0), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=w,
                    center=True, pad_mode='reflect', return_complex=True).abs()
    with torch.no_grad():
        mask = compute_psychoacoustic_mask(original, n_fft, hop_length, sr).squeeze(0)
    t = min(nm.shape[-1], mask.shape[-1])
    return torch.mean(F.relu(nm[..., :t] - mask[..., :t]))


def apply_psychoacoustic_clamp(delta, original, n_fft=1024, hop_length=256, sr=16000):
    device = delta.device
    with torch.no_grad():
        mask = compute_psychoacoustic_mask(original, n_fft, hop_length, sr).squeeze(0)
        w = torch.hann_window(n_fft, device=device)
        d = torch.stft(delta.squeeze(0), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=w,
                       center=True, pad_mode='reflect', return_complex=True)
        t = min(d.shape[-1], mask.shape[-1])
        scale = torch.clamp(mask[..., :t] / d[..., :t].abs().clamp(min=1e-12), max=1.0)
        dc = d[..., :t] * scale
        if d.shape[-1] > t:
            dc = torch.cat([dc, d[..., t:]], dim=-1)
        delta.data.copy_(torch.istft(dc, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=w,
                                     length=delta.shape[-1]).unsqueeze(0))


# Whisper content preservation
_WHISPER = {}
_WHISPER_HOP, _WHISPER_NFFT, _WHISPER_FRAMES = 160, 400, 3000
_WHISPER_FB = {}


def get_whisper_model(device="cpu", name="tiny"):
    key = (name, str(device))
    if key not in _WHISPER:
        import whisper
        m = whisper.load_model(name, device=device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        _WHISPER[key] = m
    return _WHISPER[key]


def _whisper_filters(n_mels, device):
    key = (n_mels, str(device))
    if key not in _WHISPER_FB:
        from whisper.audio import mel_filters
        _WHISPER_FB[key] = mel_filters(device, n_mels).T
    return _WHISPER_FB[key]


def _differentiable_log_mel(waveform, n_mels, device):
    w = torch.hann_window(_WHISPER_NFFT, device=device)
    stft = torch.stft(waveform.squeeze(0), n_fft=_WHISPER_NFFT, hop_length=_WHISPER_HOP, win_length=_WHISPER_NFFT,
                      window=w, center=True, pad_mode="reflect", return_complex=True)
    mag = stft[..., :-1].abs() ** 2
    mel = torch.matmul(_whisper_filters(n_mels, device).T, mag)
    lm = torch.log10(torch.clamp(mel, min=1e-10))
    lm = torch.maximum(lm, lm.max() - 8.0)
    lm = ((lm + 4.0) / 4.0).unsqueeze(0)
    return lm


def _pad30(x):
    n = 16000 * 30
    if x.shape[-1] > n:
        raise ValueError("Whisper content training needs aligned references of at most 30s")
    return F.pad(x, (0, n - x.shape[-1]))


def _get_tokenizer(model):
    from whisper.tokenizer import get_tokenizer
    try:
        return get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language="en", task="transcribe")
    except TypeError:
        return get_tokenizer(model.is_multilingual, language="en", task="transcribe")


def prepare_whisper_targets(original, ref_text=None, device="cpu"):
    """
    Precompute (once per audio) the clean encoder frames and, if a reference transcript is available,
    the token sequence used for the teacher-forced cross-entropy.
    """
    model = get_whisper_model(device)
    n_mels = model.dims.n_mels
    with torch.no_grad():
        mel = _differentiable_log_mel(_pad30(original), n_mels, device)
        enc = model.encoder(mel).squeeze(0)
    pack = {"enc_orig": enc, "tokens": None}
    if ref_text and ref_text.strip():
        tok = _get_tokenizer(model)
        sot = list(tok.sot_sequence_including_notimestamps)
        seq = (sot + tok.encode(" " + ref_text.strip()) + [tok.eot])[:model.dims.n_text_ctx]
        pack["tokens"] = {"inp": torch.tensor(seq[:-1], device=device), "lab": torch.tensor(seq[1:], device=device),
                          "start": len(sot) - 1}
    return pack


def whisper_losses(perturbed, pack, n_samples, device="cpu", want_ce=True):
    """
    Returns (cos_loss, ce_loss). cos_loss = mean over VALID frames only (ceil(L/320)) of 1-cos,
    so zero padding no longer dominates. ce_loss = teacher-forced CE of the reference transcript.
    """
    model = get_whisper_model(device)
    n_mels = model.dims.n_mels
    mel = _differentiable_log_mel(_pad30(perturbed), n_mels, device)
    enc_p = model.encoder(mel).squeeze(0)
    n_valid = min(1500, max(1, int(math.ceil(n_samples / 320))))
    cos_loss = (1.0 - F.cosine_similarity(pack["enc_orig"][:n_valid], enc_p[:n_valid], dim=-1)).mean()
    ce = None
    if want_ce and pack.get("tokens") is not None:
        t = pack["tokens"]
        logits = model.decoder(t["inp"].unsqueeze(0), enc_p.unsqueeze(0))
        ce = F.cross_entropy(logits[0, t["start"]:], t["lab"][t["start"]:])
    return cos_loss, ce


# Model construction / projection
SF_KEYS = ["beta_limit", "sq_limit", "lpc_limit", "gain_limit", "n_tilt_stages", "n_sq_basis", "n_bands"]


def build_model(config, length, device):
    mt = config.get("model_type", "sf_only")
    lr = config.get("lr", 0.005)
    sf_kw = {k: config[k] for k in SF_KEYS if k in config}
    if mt in ("phase_mag", "phase_mag_hybrid"):
        m = PhaseMagAttacker(length, max_phase_ratio=config.get("max_phase_ratio", 0.80),
                             max_mag_ratio=config.get("max_mag_ratio", 0.15),
                             use_sf=config.get("use_sf", False), sf_kwargs=sf_kw).to(device)
        groups = [{"params": [m.delta_phase], "lr": lr * 4}, {"params": [m.delta_mag], "lr": lr * 4}]
    elif mt in ("smooth_phase_mag", "smooth_phase"):
        m = SmoothPhaseAttacker(length, max_phase_ratio=config.get("max_phase_ratio", 0.80),
                                max_mag_ratio=config.get("max_mag_ratio", 0.15),
                                protect_below_hz=config.get("protect_below_hz", 300),
                                use_sf=config.get("use_sf", False), sf_kwargs=sf_kw).to(device)
        groups = [{"params": [m.coarse_phase], "lr": lr * 4}, {"params": [m.coarse_mag], "lr": lr * 4}]
    elif mt == "hybrid":
        m = HybridAttacker(length, max_perturb_ratio=config.get("max_perturb_ratio", 0.025), sf_kwargs=sf_kw).to(device)
        groups = [{"params": m.sf.parameters(), "lr": lr}, {"params": [m.delta], "lr": lr * 3}]
    elif mt == "delta_only":
        m = DeltaOnlyAttacker(length, max_perturb_ratio=config.get("max_perturb_ratio", 0.025)).to(device)
        groups = [{"params": m.parameters(), "lr": lr * 3}]
    else:
        m = AdaptiveSourceFilterModule(**sf_kw).to(device)
        groups = [{"params": m.parameters(), "lr": lr}]
    sf = getattr(m, "sf", None)
    if sf is not None and mt in ("phase_mag", "phase_mag_hybrid", "smooth_phase_mag", "smooth_phase"):
        groups.append({"params": sf.parameters(), "lr": lr})
    return m, optim.Adam(groups)


def project_to_snr(model, mt, waveform, rms, snr_min, iters=12):
    """Backtrack along one parameter ray and keep only a verified feasible iterate."""
    params = model.perturb_params()
    with torch.no_grad():
        def feasible():
            output = run_model(model, mt, waveform, rms).clamp(-1, 1)
            return bool(torch.isfinite(output).all() and snr_db(waveform, output) >= snr_min)

        if feasible():
            return False
        originals = [p.detach().clone() for p in params]
        for p in params:
            p.zero_()
        if not feasible():
            raise RuntimeError("Zero perturbation does not satisfy the SNR constraint")
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            mid = (lo + hi) / 2
            for p, source in zip(params, originals):
                p.copy_(source * mid)
            if feasible():
                lo = mid
            else:
                hi = mid
        for p, source in zip(params, originals):
            p.zero_() if lo == 0 else p.copy_(source * lo)
        return True


def _shrink_after_nan(model, optimizer):
    with torch.no_grad():
        for p in model.perturb_params():
            p.nan_to_num_(nan=0, posinf=0, neginf=0).mul_(0.5)
    optimizer.state.clear()


def select_verifiers(ctx, config):
    """Pick the training verifier set, per-encoder hinge targets and impostor means."""
    names = ctx["train_sets"][config.get("verifier_set", "base")]
    vs = {n: ctx["verifiers"][n] for n in names}
    embs = {n: ctx["embs_orig"][n] for n in names}
    k = config.get("tau_k", 1.0)
    cal = ctx.get("calib", {})
    imp = {n: cal.get(n, {}).get("imp_mean", 0.10) for n in names}
    tau = {n: imp[n] + k * cal.get(n, {}).get("imp_std", 0.05) for n in names}
    return vs, embs, tau, imp


def train_one(waveform, config, ctx):
    """
    Train one attacker on one waveform. Returns (protected_waveform, info_dict).
    ctx keys: verifiers, embs_orig, train_sets, calib, mfcc_t, mel_ts, whisper_pack (opt), seed
    """
    if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[-1] < 1024:
        raise ValueError("Expected one mono clip with at least 1024 samples")
    if not torch.isfinite(waveform).all() or waveform.abs().max() > 1:
        raise ValueError("Input must be finite and within [-1, 1]")
    device = waveform.device
    mt = config.get("model_type", "sf_only")
    iterations = config.get("iterations", 800)
    n = waveform.shape[-1]
    sig_rms = torch.sqrt(torch.mean(waveform ** 2))
    augmentor = DifferentiableAugmentations(sr=SR) if config.get("augmentation", False) else None
    model, optimizer = build_model(config, n, device)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations) if config.get("use_scheduler", True) else None
    verifiers, embs, taus, imps = select_verifiers(ctx, config)

    snr_min = config.get("snr_min", 20.0)
    pesq_min = config.get("pesq_min", None)
    hard_project = config.get("hard_project", True)
    constrained = config.get("constrained", False)
    lam_snr, lam_mel = config.get("lam_snr", 1.0), config.get("lam_mel", 1.0)

    wpack = ctx.get("whisper_pack")
    need_whisper = config.get("content_preserve", 0) > 0 or config.get("content_ce", 0) > 0
    if need_whisper and wpack is None:
        wpack = prepare_whisper_targets(waveform, ctx.get("ref_text"), device)

    best_sim, best_state = float('inf'), None
    fb_snr, fb_state = -float('inf'), None
    n_eligible = 0
    pesq_checks = updates = whisper_steps = whisper_ce_steps = skipped_steps = 0
    last_whisper_cos = last_whisper_ce = None

    for step in range(iterations + 1):
        optimizer.zero_grad()
        hacked = run_model(model, mt, waveform, sig_rms)
        if not torch.isfinite(hacked).all():
            skipped_steps += 1
            _shrink_after_nan(model, optimizer)
            continue
        hacked = hacked.clamp(-1, 1)
        hacked_aug = augmentor.apply_random(hacked, p=0.5) if augmentor is not None else hacked
        loss = torch.zeros((), device=device)

        # attack
        if config.get("cosine_embed", 0) > 0 and verifiers:
            if config.get("use_hinge", True):
                loss = loss + config["cosine_embed"] * cosine_hinge_loss(waveform, hacked_aug, verifiers, embs, taus)
            else:
                loss = loss + config["cosine_embed"] * cosine_embed_loss(waveform, hacked_aug, verifiers, embs)
        if "mcd" in config:
            loss = loss + config["mcd"] * (mcd_hinge_attack_loss(waveform, hacked_aug, ctx["mfcc_t"], config.get("mcd_target", 8.0))
                                           if config.get("bounded_mcd", True) else
                                           mcd_attack_loss(waveform, hacked_aug, ctx["mfcc_t"]))
        if not config.get("bounded_mcd", True):      # unbounded terms exist ONLY in legacy mode
            if "delta_mfcc" in config:
                loss = loss + config["delta_mfcc"] * delta_mfcc_attack_loss(waveform, hacked_aug, ctx["mfcc_t"])
            if "ltas" in config:
                loss = loss + config["ltas"] * ltas_divergence_loss(waveform, hacked_aug)

        # quality (always on the clean signal)
        mel_val = multi_resolution_mel_loss(waveform, hacked, ctx["mel_ts"]) if "mel_preserve" in config or constrained else None
        snr_t = snr_db(waveform, hacked)
        if "mel_preserve" in config:
            loss = loss + config["mel_preserve"] * mel_val
        if "temporal_env" in config:
            loss = loss + config["temporal_env"] * temporal_envelope_loss(waveform, hacked)
        if "snr_floor" in config:
            loss = loss + config["snr_floor"] * waveform_snr_loss(waveform, hacked, config.get("snr_target", 25.0))
        if "spectral_conv" in config:
            loss = loss + config["spectral_conv"] * spectral_convergence_loss(waveform, hacked)
        if "psy_mask" in config:
            loss = loss + config["psy_mask"] * psychoacoustic_mask_loss(waveform, hacked)
        if "subband_preserve" in config:
            loss = loss + config["subband_preserve"] * subband_preserve_loss(
                waveform, hacked, protect_below_hz=config.get("protect_below_hz", 3500))
        if constrained:                                 # Lagrangian terms (multipliers updated below)
            loss = loss + lam_snr * F.relu(snr_min - snr_t) / 10.0
            if config.get("mel_max") is not None:
                loss = loss + lam_mel * F.relu(mel_val - config["mel_max"])

        # content
        if need_whisper and step % config.get("whisper_interval", 5) == 0:
            cos_l, ce_l = whisper_losses(hacked, wpack, n, device, want_ce=config.get("content_ce", 0) > 0)
            if not torch.isfinite(cos_l) or (ce_l is not None and not torch.isfinite(ce_l)):
                raise RuntimeError("Nonfinite Whisper content loss")
            whisper_steps += 1
            last_whisper_cos = float(cos_l.detach())
            if config.get("content_ce", 0) > 0 and ce_l is None:
                raise ValueError("Requested Whisper CE needs a reference transcript")
            if ce_l is not None:
                whisper_ce_steps += 1
                last_whisper_ce = float(ce_l.detach())
            if config.get("content_preserve", 0) > 0:
                loss = loss + config["content_preserve"] * cos_l
            if ce_l is not None and config.get("content_ce", 0) > 0:
                loss = loss + config["content_ce"] * ce_l
        # (other steps add nothing: a cached constant carries no gradient)

        # regularisers (independent of the SNR budget)
        pw, mw = config.get("phase_reg_w", 0.8), config.get("mag_reg_w", 0.2)
        if mt in ("hybrid", "delta_only"):
            if "smoothness" in config:
                loss = loss + config["smoothness"] * smoothness_loss(model.delta)
            if "delta_energy" in config:
                loss = loss + config["delta_energy"] * torch.mean(model.delta ** 2)
        elif mt in ("phase_mag", "phase_mag_hybrid"):
            if "smoothness" in config:
                loss = loss + config["smoothness"] * torch.mean((model.delta_phase[:, :, 1:] - model.delta_phase[:, :, :-1]) ** 2)
            if "delta_energy" in config:
                loss = loss + config["delta_energy"] * (pw * torch.mean(model.delta_phase ** 2) + mw * torch.mean(model.delta_mag ** 2))
        elif mt in ("smooth_phase_mag", "smooth_phase"):
            if "smoothness" in config:
                loss = loss + config["smoothness"] * torch.mean((model.coarse_phase[..., 1:] - model.coarse_phase[..., :-1]) ** 2)
            if "delta_energy" in config:
                loss = loss + config["delta_energy"] * (pw * torch.mean(model.coarse_phase ** 2) + mw * torch.mean(model.coarse_mag ** 2))
        sf_mod = model if mt == "sf_only" else getattr(model, "sf", None)
        if sf_mod is not None and "param_reg" in config and hasattr(sf_mod, "last_params"):
            reg = sum(torch.mean(t ** 2) for t in sf_mod.last_params)
            loss = loss + config["param_reg"] * reg

        # Check quality on the unaugmented signal before saving.
        with torch.no_grad():
            snr_now = snr_t.item()
            if snr_now > fb_snr:
                fb_snr, fb_state = snr_now, {k: v.clone() for k, v in model.state_dict().items()}
            if snr_now >= snr_min:
                sims = []
                for nme, v in verifiers.items():
                    e = v.encode_batch(hacked)
                    c = F.cosine_similarity(embs[nme].reshape(-1), e.reshape(-1), dim=0).item()
                    sims.append((c - imps[nme]) / (1.0 - imps[nme] + 1e-6))
                sim_n = float(np.mean(sims)) if sims else 0.0
                if sim_n < best_sim:
                    ok = True
                    if pesq_min is not None:
                        pesq_checks += 1
                        pq = pesq_wb(waveform, hacked)
                        ok = (not math.isnan(pq)) and pq >= pesq_min
                    if ok:
                        best_sim = sim_n
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}   # state that produced `hacked`
                        n_eligible += 1

        if step == iterations:
            break
        if not torch.isfinite(loss) or not loss.requires_grad:
            skipped_steps += 1
            _shrink_after_nan(model, optimizer)
            continue
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if not torch.isfinite(norm):
            skipped_steps += 1
            _shrink_after_nan(model, optimizer)
            continue
        optimizer.step()
        updates += 1
        if scheduler:
            scheduler.step()

        if constrained:                                  # dual ascent on the multipliers
            lam_max = config.get("lam_max", 200.0)
            lam_snr = float(np.clip(lam_snr + config.get("eta_snr", 0.05) * (snr_min - snr_now), 0.0, lam_max))
            if config.get("mel_max") is not None and mel_val is not None:
                lam_mel = float(np.clip(lam_mel + config.get("eta_mel", 2.0) * (mel_val.item() - config["mel_max"]), 0.0, lam_max))

        use_psy = config.get("psy_mask", 0) > 0
        if mt in RMS_TYPES:
            model.clamp_all(sig_rms, original_waveform=waveform if use_psy else None, use_psy_mask=use_psy)
        elif mt == "sf_only":
            model.clamp_params()
        if hard_project:
            project_to_snr(model, mt, waveform, sig_rms, snr_min)

    selected = "gated"
    with torch.no_grad():
        if best_state is not None:
            model.load_state_dict(best_state)
            final = run_model(model, mt, waveform, sig_rms).clamp(-1, 1)
        elif not hard_project and pesq_min is None and fb_state is not None:
            model.load_state_dict(fb_state)
            final = run_model(model, mt, waveform, sig_rms).clamp(-1, 1)
            selected = "fallback_max_snr"
        else:
            final, selected = waveform.clone(), "fallback_identity"
        if not torch.isfinite(final).all() or (hard_project and snr_db(waveform, final) < snr_min):
            final, selected = waveform.clone(), "fallback_identity"
        # Confirm quality of the actual restored waveform, including numeric boundary cases.
        final_pesq = pesq_wb(waveform, final)
        if pesq_min is not None and (not math.isfinite(final_pesq) or final_pesq < pesq_min):
            final, selected = waveform.clone(), "fallback_identity"
            final_pesq = pesq_wb(waveform, final)
        relative_rms = float((final - waveform).norm() / waveform.norm().clamp_min(1e-12))
        nontrivial = relative_rms > 1e-5
        final_snr = float(snr_db(waveform, final))
        gate_pass = bool(final_snr >= snr_min and
                         (pesq_min is None or math.isfinite(final_pesq) and final_pesq >= pesq_min))
        if selected == "gated" and not nontrivial:
            selected = "identity_selected"
        # Unmodified inputs may meet quality floors; they are not successful perturbations.
        info = {"selected": selected, "relative_rms": relative_rms, "nontrivial": nontrivial,
                "quality_gate_pass": gate_pass, "nontrivial_gate_pass": nontrivial and gate_pass,
                "final_pesq": final_pesq, "pesq_checks": pesq_checks,
                "optimizer_updates": updates, "skipped_steps": skipped_steps,
                "whisper_steps": whisper_steps, "whisper_ce_steps": whisper_ce_steps,
                "last_whisper_cos": last_whisper_cos, "last_whisper_ce": last_whisper_ce,
                "n_eligible": n_eligible, "final_snr": snr_db(waveform, final).item(),
                "best_norm_sim": best_sim if best_sim != float('inf') else float('nan'),
                "lam_snr": lam_snr, "lam_mel": lam_mel}
    return final, info


# Experiment definitions
def bench_cfg(model_type, family, **kw):
    cfg = dict(model_type=model_type, family=family, iterations=800, lr=0.008, augmentation=True,
               snr_min=20.0, hard_project=True, pesq_min=None,
               use_hinge=True, bounded_mcd=True, constrained=True,
               cosine_embed=5.0, tau_k=1.0, mel_preserve=1.0, mel_max=0.35, lam_snr=1.0, lam_mel=1.0,
               lam_max=200.0, eta_snr=0.05, eta_mel=2.0, temporal_env=2.0,
               content_preserve=3.0, content_ce=1.0, whisper_interval=5,
               smoothness=5.0, delta_energy=2.0, phase_reg_w=0.8, mag_reg_w=0.2,
               verifier_set="base", use_sf=False, protect_below_hz=300, control_ref=False)
    cfg.update(kw)
    return cfg


PHASE_SWEEP = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80]
MAG_SWEEP = [0.02, 0.05, 0.10, 0.15, 0.20]
SNR_SWEEP = [10, 15, 20, 25, 30]
EPS_SWEEP = [0.01, 0.03, 0.10, 0.30]          # fraction of signal RMS (0.1 ~ 20 dB, 0.3 ~ 10 dB)


def _sm(p, m, snr, **kw):
    return (f"SMOOTH_p{int(round(p * 100))}_m{int(round(m * 1000))}_snr{snr}",
            bench_cfg("smooth_phase_mag", "smooth_phase", max_phase_ratio=p, max_mag_ratio=m, snr_min=float(snr), **kw))


def _raw(p, m, snr, **kw):
    return (f"RAW_p{int(round(p * 100))}_m{int(round(m * 1000))}_snr{snr}",
            bench_cfg("phase_mag", "raw_phase", max_phase_ratio=p, max_mag_ratio=m, snr_min=float(snr), **kw))


def _dl(eps, snr, **kw):
    return (f"DELTA_e{int(round(eps * 1000))}_snr{snr}",
            bench_cfg("delta_only", "delta_only", max_perturb_ratio=eps, snr_min=float(snr),
                      mel_preserve=1.0, **kw))


def build_experiments(profile="core", legacy=False):
    """
    Returns (experiments dict, ordered control-reference names).
    profile: smoke (core @ 40 its) | core | full (core + sweeps)
    """
    if profile == "integration":
        # Two actual optimizer updates, meant only for verifying model wiring.
        return {"integration_delta": bench_cfg("delta_only", "delta_only", max_perturb_ratio=0.1,
                iterations=2, content_preserve=0, content_ce=0, augmentation=False)}, []
    exps = {}

    def add(item):
        exps.setdefault(item[0], item[1])   # first definition wins (keeps control_ref flags)

    core = [
        _sm(0.8, 0.15, 20, control_ref=True),
        _raw(0.8, 0.15, 20, control_ref=True),
        _sm(0.8, 0.02, 20),
        _raw(0.8, 0.02, 20),
        _dl(0.10, 20, control_ref=True),
        ("SF_snr20", bench_cfg("sf_only", "sf_only", beta_limit=0.45, sq_limit=0.60, lpc_limit=0.03, gain_limit=0.25,
                               param_reg=0.3, iterations=1200, lr=0.008)),
    ]
    for it in core:
        add(it)
    nm, cfg = _sm(0.8, 0.15, 20, control_ref=True, verifier_set="base+cloner")
    exps[nm + "_clEnc"] = {**cfg, "family": "smooth_phase+cloner_enc"}

    if profile == "full":
        for snr in SNR_SWEEP:
            add(_sm(0.8, 0.02, snr, control_ref=True))
            add(_raw(0.8, 0.02, snr))
        for p in PHASE_SWEEP:
            add(_sm(p, 0.02, 10))
        for m in MAG_SWEEP:
            add(_sm(0.4, m, 10))
        for e in EPS_SWEEP:
            add(_dl(e, 10))
    if profile == "smoke":
        for c in exps.values():
            c["iterations"] = 40
            c["whisper_interval"] = 20
    refs = [k for k, v in exps.items() if v.get("control_ref")]
    if profile == "smoke":
        refs = refs[:1]
    if legacy:
        for k, v in LEGACY_EXPERIMENTS.items():
            exps.setdefault(k, v)
    return exps, refs


def _legacy(model_type, **kw):
    cfg = dict(model_type=model_type, family="legacy_" + model_type, use_hinge=False, bounded_mcd=False,
               constrained=False, hard_project=False, snr_min=0.0, control_ref=False, content_ce=0.0,
               whisper_interval=10, verifier_set="base")
    cfg.update(kw)
    return cfg


# Historical configs, preserved for reproducibility. They run with the OLD loss recipe (unbounded
# attack terms, no hinge, no projection) but still use the corrected clean-signal checkpointing
# (snr gate disabled with snr_min=0 -> picks lowest-similarity iterate like v5, but on the clean signal).
LEGACY_EXPERIMENTS = {
    "LEG_CTRL_sf_moderate": _legacy("sf_only", iterations=800, beta_limit=0.35, lpc_limit=0.025, gain_limit=0.20,
                                    mcd=1.5, delta_mfcc=1.0, cosine_embed=2.0, mel_preserve=10.0, snr_floor=40.0,
                                    snr_target=15.0, param_reg=1.0),
    "LEG_ABL_delta_only": _legacy("delta_only", iterations=1000, lr=0.005, max_perturb_ratio=0.025, mcd=2.0,
                                  cosine_embed=3.0, delta_mfcc=1.0, mel_preserve=12.0, snr_floor=40.0,
                                  snr_target=25.0, smoothness=100.0, delta_energy=400.0),
    "LEG_ABL_sf_only": _legacy("sf_only", iterations=1200, lr=0.008, beta_limit=0.45, sq_limit=0.60,
                               lpc_limit=0.030, gain_limit=0.25, mcd=2.5, cosine_embed=3.0, delta_mfcc=1.5, ltas=0.5,
                               mel_preserve=8.0, snr_floor=30.0, snr_target=20.0, param_reg=0.3),
    "LEG_ABL_sf_tiny_delta": _legacy("hybrid", iterations=1200, lr=0.006, max_perturb_ratio=0.005, beta_limit=0.40,
                                     sq_limit=0.55, lpc_limit=0.028, gain_limit=0.22, mcd=2.5, cosine_embed=3.0,
                                     delta_mfcc=1.5, ltas=0.5, mel_preserve=10.0, temporal_env=5.0, snr_floor=35.0,
                                     snr_target=22.0, spectral_conv=10.0, smoothness=200.0, delta_energy=2000.0,
                                     param_reg=0.5, content_preserve=5.0),
    "LEG_ROB_sf_robust": _legacy("sf_only", iterations=1500, lr=0.008, augmentation=True, beta_limit=0.45,
                                 sq_limit=0.60, lpc_limit=0.030, gain_limit=0.25, mcd=2.5, cosine_embed=3.0,
                                 delta_mfcc=1.5, ltas=0.5, mel_preserve=8.0, snr_floor=30.0, snr_target=20.0,
                                 param_reg=0.3, content_preserve=5.0),
    "LEG_ROB_hybrid_robust": _legacy("hybrid", iterations=1500, lr=0.006, augmentation=True, max_perturb_ratio=0.005,
                                     beta_limit=0.45, sq_limit=0.60, lpc_limit=0.030, gain_limit=0.25, mcd=2.5,
                                     cosine_embed=3.0, delta_mfcc=1.5, ltas=0.5, mel_preserve=8.0, temporal_env=5.0,
                                     snr_floor=30.0, snr_target=20.0, spectral_conv=8.0, smoothness=200.0,
                                     delta_energy=2000.0, param_reg=0.3, content_preserve=5.0),
    "LEG_HYB_gentle": _legacy("hybrid", iterations=1000, lr=0.005, max_perturb_ratio=0.015, beta_limit=0.30,
                              lpc_limit=0.020, gain_limit=0.15, mcd=1.5, cosine_embed=2.0, mel_preserve=20.0,
                              temporal_env=10.0, snr_floor=60.0, snr_target=30.0, spectral_conv=20.0,
                              smoothness=150.0, delta_energy=800.0, param_reg=1.5),
    "LEG_HYB_strong": _legacy("hybrid", iterations=1200, lr=0.005, max_perturb_ratio=0.035, beta_limit=0.30,
                              lpc_limit=0.020, gain_limit=0.15, mcd=2.0, cosine_embed=3.0, delta_mfcc=1.0, ltas=0.5,
                              mel_preserve=8.0, temporal_env=5.0, snr_floor=30.0, snr_target=20.0, spectral_conv=8.0,
                              smoothness=80.0, delta_energy=200.0, param_reg=0.5),
    "LEG_HYB_optimal": _legacy("hybrid", iterations=1500, lr=0.004, augmentation=True, max_perturb_ratio=0.020,
                               beta_limit=0.30, sq_limit=0.50, lpc_limit=0.020, gain_limit=0.15, mcd=2.0,
                               cosine_embed=3.0, delta_mfcc=1.0, ltas=0.5, mel_preserve=15.0, temporal_env=8.0,
                               snr_floor=40.0, snr_target=22.0, spectral_conv=10.0, smoothness=100.0,
                               delta_energy=300.0, param_reg=0.5, content_preserve=5.0),
    "LEG_PSY_hybrid": _legacy("hybrid", iterations=1500, lr=0.003, augmentation=True, max_perturb_ratio=0.015,
                              beta_limit=0.25, sq_limit=0.50, lpc_limit=0.015, gain_limit=0.12, mcd=2.0,
                              cosine_embed=2.5, delta_mfcc=0.8, ltas=0.5, mel_preserve=20.0, temporal_env=10.0,
                              snr_floor=50.0, snr_target=30.0, spectral_conv=12.0, psy_mask=50.0, smoothness=120.0,
                              delta_energy=400.0, param_reg=0.5, content_preserve=3.0),
    "LEG_SUBBAND_hybrid": _legacy("hybrid", iterations=1500, lr=0.004, augmentation=True, max_perturb_ratio=0.04,
                                  beta_limit=0.30, sq_limit=0.50, lpc_limit=0.020, gain_limit=0.15, mcd=2.0,
                                  cosine_embed=3.0, delta_mfcc=1.0, ltas=0.5, subband_preserve=40.0,
                                  protect_below_hz=3500, mel_preserve=5.0, temporal_env=5.0, snr_floor=20.0,
                                  snr_target=15.0, smoothness=80.0, delta_energy=150.0, param_reg=0.5,
                                  content_preserve=3.0),
    # Old "PHASE70/80_hybrid" under their honest names (phase in units of pi, magnitude as fractional gain)
    "LEG_phase_0.7pi_mag_0.03": _legacy("phase_mag", iterations=800, lr=0.005, augmentation=True, max_phase_ratio=0.70,
                                        max_mag_ratio=0.03, mcd=1.5, cosine_embed=3.0, delta_mfcc=0.8,
                                        mel_preserve=12.0, temporal_env=8.0, snr_floor=40.0, snr_target=20.0,
                                        spectral_conv=8.0, smoothness=100.0, delta_energy=200.0, content_preserve=3.0),
    "LEG_phase_0.8pi_mag_0.02": _legacy("phase_mag", iterations=800, lr=0.005, augmentation=True, max_phase_ratio=0.80,
                                        max_mag_ratio=0.02, mcd=1.5, cosine_embed=3.0, delta_mfcc=0.8,
                                        mel_preserve=12.0, temporal_env=8.0, snr_floor=40.0, snr_target=20.0,
                                        spectral_conv=8.0, smoothness=100.0, delta_energy=200.0, content_preserve=3.0),
}
