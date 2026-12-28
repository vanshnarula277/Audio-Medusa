"""Exercise the optimizer on a synthetic signal and a toy differentiable verifier."""
import argparse

import torch

from audio_medusa.training import snr_db, train_one


class ToyVerifier:
    def encode_batch(self, waveform):
        return torch.stack((waveform[:, ::3].mean(dim=1), waveform[:, 1::3].mean(dim=1),
                            waveform[:, 2::3].mean(dim=1), waveform.square().mean(dim=1)), dim=1)


def demo(model_type):
    torch.manual_seed(42)
    t = torch.arange(4096) / 16000
    x = (0.3 * torch.sin(2 * torch.pi * 180 * t) + 0.1 * torch.sin(2 * torch.pi * 440 * t))[None]
    verifier = ToyVerifier()
    context = {"verifiers": {"toy": verifier}, "embs_orig": {"toy": verifier.encode_batch(x)},
               "train_sets": {"base": ["toy"]}}
    config = {"model_type": model_type, "iterations": 5, "lr": 0.02, "snr_min": 24,
              "cosine_embed": 1, "max_perturb_ratio": 0.4, "use_scheduler": False}
    protected, info = train_one(x, config, context)
    return x, protected, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="delta_only",
                    choices=["delta_only", "sf_only", "hybrid", "phase_mag", "smooth_phase_mag"])
    args = ap.parse_args()
    x, protected, info = demo(args.model)
    print(f"Synthetic CPU check: {info['selected']}, SNR {snr_db(x, protected):.2f} dB, {protected.shape[-1]} samples")
