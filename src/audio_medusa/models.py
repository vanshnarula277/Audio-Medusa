"""Waveform, source-filter and spectral perturbations. The trainer projects the parameters returned by perturb_params() onto the SNR constraint."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

SR = 16000


def real_signal_phase(phase, n_fft):
    """A one-sided real-signal spectrum has real DC and, for even FFTs, Nyquist."""
    phase = phase.clone()
    phase[..., 0, :] = 0
    if n_fft % 2 == 0:
        phase[..., -1, :] = 0
    return phase


class AdaptiveSourceFilterModule(nn.Module):
    """Frame-conditioned source-filter perturbation (LPC offsets, EQ, phase warp, tilt)."""

    def __init__(self, order=16, n_tilt_stages=1, n_sq_basis=8, n_bands=8,
                 beta_limit=0.35, sq_limit=0.50, lpc_limit=0.02, gain_limit=0.20,
                 n_fft=1024, hop_length=256):
        super().__init__()
        self.order, self.n_tilt_stages, self.n_sq_basis, self.n_bands = order, n_tilt_stages, n_sq_basis, n_bands
        self.beta_limit, self.sq_limit, self.lpc_limit, self.gain_limit = beta_limit, sq_limit, lpc_limit, gain_limit
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, n_fft
        self.mel_spec = T.MelSpectrogram(sample_rate=SR, n_fft=n_fft, hop_length=hop_length, n_mels=80)
        self.out_dim = n_tilt_stages + n_sq_basis + order + n_bands
        self.net = nn.Sequential(
            nn.Conv1d(80, 128, kernel_size=3, padding=1), nn.LeakyReLU(0.2), nn.InstanceNorm1d(128),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.LeakyReLU(0.2), nn.InstanceNorm1d(128),
            nn.Conv1d(128, self.out_dim, kernel_size=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('window', torch.hann_window(n_fft))
        self.register_buffer('band_edges', torch.tensor([0, 300, 700, 1200, 2000, 3000, 4500, 6000, 8000],
                                                        dtype=torch.float32))

    def forward(self, x):
        B, L = x.shape
        dev = x.device
        mel = torch.log(self.mel_spec(x) + 1e-5)
        T_frames = mel.shape[-1]
        params = self.net(mel)
        idx = 0
        betas = torch.tanh(params[:, idx:idx + self.n_tilt_stages, :]) * self.beta_limit
        idx += self.n_tilt_stages
        sq_coeffs = torch.tanh(params[:, idx:idx + self.n_sq_basis, :]) * self.sq_limit
        idx += self.n_sq_basis
        lpc_offsets = torch.tanh(params[:, idx:idx + self.order, :]) * self.lpc_limit
        idx += self.order
        band_gains = torch.tanh(params[:, idx:idx + self.n_bands, :]) * self.gain_limit

        X = torch.stft(x, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                       window=self.window, return_complex=True)
        T_stft = X.shape[-1]
        if T_frames != T_stft:
            m = min(T_frames, T_stft)
            betas, sq_coeffs, lpc_offsets, band_gains = (t[:, :, :m] for t in (betas, sq_coeffs, lpc_offsets, band_gains))
            X = X[:, :, :m]
            T_frames = m

        P = X.abs() ** 2
        autocorr = torch.fft.irfft(P, n=self.n_fft, dim=1)
        r = autocorr[:, :self.order + 1, :]
        r_bt = r.transpose(1, 2).reshape(B * T_frames, self.order + 1)
        lags = torch.arange(self.order, device=dev)
        R_bt = r_bt[:, (lags[:, None] - lags).abs()]
        R_bt = R_bt + torch.eye(self.order, device=dev, dtype=x.dtype) * 1e-5
        a_bt = torch.linalg.solve(R_bt, r_bt[:, 1:])
        a_bt_orig = torch.cat([torch.ones(B * T_frames, 1, device=dev), -a_bt], dim=1)
        a_orig = a_bt_orig.view(B, T_frames, self.order + 1).transpose(1, 2)

        a_pert = a_orig.clone()
        a_pert[:, 1:, :] = a_orig[:, 1:, :] + lpc_offsets

        A_p = F.pad(a_orig, (0, 0, 0, self.n_fft - a_orig.shape[1]))
        A_f = torch.fft.rfft(A_p, n=self.n_fft, dim=1)
        E = X * A_f
        A_p_pert = F.pad(a_pert, (0, 0, 0, self.n_fft - a_pert.shape[1]))
        A_pert_f = torch.fft.rfft(A_p_pert, n=self.n_fft, dim=1)

        mag = E.abs()
        fb = torch.linspace(0, math.pi, mag.shape[1], device=dev)
        disp = torch.zeros(B, mag.shape[1], T_frames, device=dev)
        for k in range(self.n_sq_basis):
            disp = disp + sq_coeffs[:, k:k + 1, :] * torch.sin((k + 1) * fb).unsqueeze(0).unsqueeze(2)
        E_w = E * torch.polar(torch.ones_like(disp), disp)

        A_mag_sq = A_pert_f.abs() ** 2
        # Regularize the correction so zero offsets give identity even at spectral nulls.
        X_r = X + (E_w - X * A_pert_f) * A_pert_f.conj() / (A_mag_sq + 1e-4)

        fhz = torch.linspace(0, SR / 2, mag.shape[1], device=dev)
        gp = torch.zeros(B, mag.shape[1], T_frames, device=dev)
        for b in range(self.n_bands):
            lo, hi = self.band_edges[b], self.band_edges[b + 1]
            mask = torch.sigmoid((fhz - lo) / 50) * torch.sigmoid((hi - fhz) / 50)
            gp = gp + band_gains[:, b:b + 1, :] * mask.unsqueeze(0).unsqueeze(2)
        X_r = X_r * torch.exp(gp)

        for k in range(self.n_tilt_stages):
            w = fb.unsqueeze(0).unsqueeze(2)
            X_r = X_r * (1.0 - betas[:, k:k + 1, :] * torch.polar(torch.ones_like(w), -w))

        out = torch.istft(X_r, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                          window=self.window, length=L)
        self.last_params = (betas, sq_coeffs, lpc_offsets, band_gains)
        return out

    def perturb_params(self):
        return [self.net[-1].weight, self.net[-1].bias]

    def clamp_params(self):
        pass  # bounds are enforced by tanh inside forward()


class HybridAttacker(nn.Module):
    """Source-filter + additive waveform perturbation (legacy)."""

    def __init__(self, audio_length, order=16, max_perturb_ratio=0.025, sf_kwargs=None):
        super().__init__()
        self.sf = AdaptiveSourceFilterModule(order=order, **(sf_kwargs or {}))
        self.delta = nn.Parameter(torch.zeros(1, audio_length))
        self.max_ratio = max_perturb_ratio

    def perturb_params(self):
        return [*self.sf.perturb_params(), self.delta]

    def forward(self, x, signal_rms):
        sf_out = self.sf(x)
        max_amp = signal_rms * self.max_ratio
        d = torch.clamp(self.delta, -max_amp, max_amp)
        dl = min(d.shape[-1], sf_out.shape[-1])
        return sf_out[..., :dl] + d[..., :dl]

    def clamp_all(self, signal_rms, original_waveform=None, use_psy_mask=False):
        self.sf.clamp_params()
        ma = (signal_rms * self.max_ratio).item()
        with torch.no_grad():
            self.delta.data.clamp_(-ma, ma)
        if use_psy_mask and original_waveform is not None:
            from .training import apply_psychoacoustic_clamp
            apply_psychoacoustic_clamp(self.delta, original_waveform)


class DeltaOnlyAttacker(nn.Module):
    """Waveform perturbation only (ablation / baseline)."""

    def __init__(self, audio_length, max_perturb_ratio=0.025):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(1, audio_length))
        self.max_ratio = max_perturb_ratio

    def perturb_params(self):
        return [self.delta]

    def forward(self, x, signal_rms):
        max_amp = signal_rms * self.max_ratio
        d = torch.clamp(self.delta, -max_amp, max_amp)
        dl = min(d.shape[-1], x.shape[-1])
        return x[..., :dl] + d[..., :dl]

    def clamp_all(self, signal_rms, original_waveform=None, use_psy_mask=False):
        ma = (signal_rms * self.max_ratio).item()
        with torch.no_grad():
            self.delta.data.clamp_(-ma, ma)


class PhaseMagAttacker(nn.Module):
    """
    Free per-bin STFT perturbation: phase shift = max_phase_ratio*pi*tanh(dp),
    magnitude scale = 1 + max_mag_ratio*tanh(dm).

    max_phase_ratio is a fraction of pi (radians) and max_mag_ratio is a
    fractional gain. They are different units, NOT a "70/30" or "80/20" split of a budget.
    Because every bin is independent, the modified STFT is generally inconsistent: after
    the iSTFT the re-analysed magnitudes change too. Earlier claims that PESQ is "phase-blind"
    were not supported by measurement (PESQ stayed near its floor). Use SmoothPhaseAttacker
    for a more consistent parametrisation and always verify with matched-quality controls.
    """

    def __init__(self, audio_length, n_fft=1024, hop_length=256, max_phase_ratio=0.80, max_mag_ratio=0.15,
                 use_sf=False, sf_kwargs=None):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.max_phase_ratio, self.max_mag_ratio = max_phase_ratio, max_mag_ratio
        self.sf = AdaptiveSourceFilterModule(**(sf_kwargs or {})) if use_sf else None
        n_freqs = n_fft // 2 + 1
        n_frames = (audio_length // hop_length) + 10
        self.delta_phase = nn.Parameter(torch.zeros(1, n_freqs, n_frames))
        self.delta_mag = nn.Parameter(torch.zeros(1, n_freqs, n_frames))

    def perturb_params(self):
        return [self.delta_phase, self.delta_mag, *(self.sf.perturb_params() if self.sf is not None else [])]

    def forward(self, x, signal_rms=None):
        x_base = self.sf(x) if self.sf is not None else x
        L = x_base.shape[-1]
        window = torch.hann_window(self.n_fft, device=x.device)
        X = torch.stft(x_base, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
                       window=window, center=True, pad_mode='reflect', return_complex=True)
        T_ = X.shape[-1]
        if T_ > self.delta_phase.shape[-1]:
            raise ValueError("Input exceeds the audio length used to build the phase model")
        phase_shift = (self.max_phase_ratio * math.pi) * torch.tanh(self.delta_phase[..., :T_])
        mag_scale = 1.0 + self.max_mag_ratio * torch.tanh(self.delta_mag[..., :T_])
        X_pert = X * torch.polar(mag_scale, real_signal_phase(phase_shift, self.n_fft))
        return torch.istft(X_pert, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
                           window=window, center=True, length=L)

    def clamp_all(self, signal_rms=None, original_waveform=None, use_psy_mask=False):
        if self.sf is not None:
            self.sf.clamp_params()
        with torch.no_grad():
            self.delta_phase.data.clamp_(-2.5, 2.5)
            self.delta_mag.data.clamp_(-2.5, 2.5)


class SmoothPhaseAttacker(nn.Module):
    """
    Phase/magnitude perturbation on a coarse (f_res x t_res) grid, bilinearly upsampled.
    Neighbouring bins/frames move coherently => far less temporal smearing than per-bin noise.
    Both phase and gain fields are zero below `protect_below_hz` in the edited STFT.
    """

    def __init__(self, audio_length, n_fft=1024, hop_length=256, f_res=33, t_res=None,
                 max_phase_ratio=0.80, max_mag_ratio=0.15, protect_below_hz=300, sr=16000,
                 use_sf=False, sf_kwargs=None):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.max_phase_ratio, self.max_mag_ratio = max_phase_ratio, max_mag_ratio
        self.sf = AdaptiveSourceFilterModule(**(sf_kwargs or {})) if use_sf else None
        n_freqs = n_fft // 2 + 1
        n_frames = (audio_length // hop_length) + 10
        t_res = t_res or max(4, n_frames // 8)
        self.coarse_phase = nn.Parameter(torch.zeros(1, 1, f_res, t_res))
        self.coarse_mag = nn.Parameter(torch.zeros(1, 1, f_res, t_res))
        mask = (torch.fft.rfftfreq(n_fft, d=1 / sr) >= protect_below_hz).float()[None, :, None]
        self.register_buffer("freq_mask", mask)

    def perturb_params(self):
        return [self.coarse_phase, self.coarse_mag, *(self.sf.perturb_params() if self.sf is not None else [])]

    def forward(self, x, signal_rms=None):
        x_base = self.sf(x) if self.sf is not None else x
        L = x_base.shape[-1]
        window = torch.hann_window(self.n_fft, device=x.device)
        X = torch.stft(x_base, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
                       window=window, center=True, pad_mode='reflect', return_complex=True)
        n_f, n_t = X.shape[-2:]
        up_p = F.interpolate(self.coarse_phase, size=(n_f, n_t), mode='bilinear', align_corners=True).squeeze(1)
        up_m = F.interpolate(self.coarse_mag, size=(n_f, n_t), mode='bilinear', align_corners=True).squeeze(1)
        mask = self.freq_mask[:, :n_f, :].expand(-1, -1, n_t)
        phase_shift = (self.max_phase_ratio * math.pi) * torch.tanh(up_p) * mask
        mag_scale = 1.0 + self.max_mag_ratio * torch.tanh(up_m) * mask
        X_pert = X * torch.polar(mag_scale, real_signal_phase(phase_shift, self.n_fft))
        return torch.istft(X_pert, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
                           window=window, center=True, length=L)

    def clamp_all(self, signal_rms=None, original_waveform=None, use_psy_mask=False):
        if self.sf is not None:
            self.sf.clamp_params()
        with torch.no_grad():
            self.coarse_phase.data.clamp_(-2.5, 2.5)
            self.coarse_mag.data.clamp_(-2.5, 2.5)


# Differentiable augmentations (EOT)
class DifferentiableAugmentations:
    def __init__(self, sr=16000):
        self.sr = sr
        self._mel_cache = {}

    def random_gain(self, x, min_db=-3.0, max_db=3.0):
        g = torch.empty(1, device=x.device).uniform_(min_db, max_db)
        return x * (10.0 ** (g / 20.0))

    def random_lowpass(self, x, min_cutoff=4000, max_cutoff=7000):
        L = x.shape[-1]
        X = torch.fft.rfft(x, n=L)
        freqs = torch.linspace(0, self.sr / 2, X.shape[-1], device=x.device)
        cutoff = torch.empty(1, device=x.device).uniform_(min_cutoff, max_cutoff).item()
        return torch.fft.irfft(X * torch.sigmoid((cutoff - freqs) / 200.0).unsqueeze(0), n=L)

    def random_noise(self, x, min_snr=20.0, max_snr=40.0):
        snr_db = torch.empty(1, device=x.device).uniform_(min_snr, max_snr).item()
        noise_power = torch.mean(x ** 2) / (10.0 ** (snr_db / 10.0))
        return x + torch.randn_like(x) * torch.sqrt(noise_power + 1e-10)

    def random_resample(self, x):
        L = x.shape[-1]
        down = F.interpolate(x.unsqueeze(0), size=L // 2, mode='linear', align_corners=False)
        return F.interpolate(down, size=L, mode='linear', align_corners=False).squeeze(0)

    def _mel_fb(self, n_mels, n_bins, device):
        key = (n_mels, n_bins, str(device))
        if key not in self._mel_cache:
            mel_fb = torch.zeros(n_mels, n_bins, device=device)
            mel_f = torch.linspace(0, 2595 * np.log10(1 + self.sr / 2 / 700), n_mels + 2, device=device)
            mel_f = 700 * (10 ** (mel_f / 2595) - 1)
            fbins = torch.linspace(0, self.sr / 2, n_bins, device=device)
            for i in range(n_mels):
                lo, c, hi = mel_f[i], mel_f[i + 1], mel_f[i + 2]
                up = (fbins - lo) / (c - lo + 1e-8)
                dn = (hi - fbins) / (hi - c + 1e-8)
                mel_fb[i] = torch.clamp(torch.minimum(up, dn), min=0.0)
            self._mel_cache[key] = mel_fb
        return self._mel_cache[key]

    def mel_reconstruction(self, x, n_fft=1024, n_mels=80):
        window = torch.hann_window(n_fft, device=x.device)
        stft = torch.stft(x.squeeze(0), n_fft=n_fft, hop_length=256, return_complex=True, window=window)
        mag, phase = stft.abs(), stft.angle()
        mel_fb = self._mel_fb(n_mels, mag.shape[0], x.device)
        rec = torch.matmul(mel_fb.T, torch.matmul(mel_fb, mag))
        rec = rec * (mag.sum() / (rec.sum() + 1e-8))
        out = torch.istft(torch.polar(rec, phase), n_fft=n_fft, hop_length=256, window=window, length=x.shape[-1])
        return out.unsqueeze(0)

    def apply_random(self, x, p=0.5):
        if torch.rand(1).item() < p:
            x = self.random_gain(x)
        if torch.rand(1).item() < p:
            x = self.random_lowpass(x)
        if torch.rand(1).item() < p * 0.7:
            x = self.random_noise(x)
        if torch.rand(1).item() < p * 0.3:
            x = self.random_resample(x)
        if torch.rand(1).item() < p * 0.4:
            x = self.mel_reconstruction(x)
        return x
