"""Reference controls and optimization with the same clean and narrowband channels."""
import math
import torch
from torch.nn.functional import cosine_similarity
from .training import snr_db, pesq_wb, multi_resolution_mel_loss
from .evaluation import _bandlimit


def project(clean, change, floor_db):
    radius = clean.norm() * 10 ** (-(floor_db + 0.01) / 20)
    ratio = torch.clamp(radius / change.norm().clamp_min(1e-12), max=1)
    return (clean + ratio * change).clamp(-1, 1)


def admissible(clean, candidate, snr=20., pesq=3.):
    if not torch.isfinite(candidate).all() or snr_db(clean, candidate).item() < snr:
        return False
    score = pesq_wb(clean, candidate)
    return math.isfinite(score) and score >= pesq


def gated_bandwidth(clean, snr=20., pesq=3.):
    """Blend the 8 kHz round trip back into clean until both gates pass."""
    raw = _bandlimit(clean).clamp(-1,1)
    if admissible(clean,raw,snr,pesq):
        return raw
    difference = project(clean, raw-clean, snr) - clean
    for weight in (1., .8, .6, .4, .2, .1):
        candidate = clean + weight * difference
        if admissible(clean,candidate,snr,pesq):
            return candidate
    return clean.clone()


def channel_loss(scores):
    return 0.1 * torch.logsumexp(scores / 0.1, dim=0)


def paired_edit(clean, encoders, calibration, mel, steps=4, warm=True):
    """Optimize only the two development encoders, with a matched reference per channel."""
    if clean.ndim!=2 or clean.shape[0]!=1 or clean.shape[1]<1024:
        raise ValueError("Expected a mono reference")
    if not torch.isfinite(clean).all() or clean.abs().max()>1 or clean.norm()==0:
        raise ValueError("Invalid reference")
    names = ("ecapa","xvector")
    if set(encoders)!=set(names):
        raise ValueError("Expected only the two training encoders")
    floors = {k:float(calibration[k]["imp_mean"]) for k in names}
    if any(not -1<=x<1 for x in floors.values()):
        raise ValueError("Invalid impostor mean")
    with torch.no_grad():
        targets = {(k,j):encoders[k].encode_batch(w).detach().flatten()
                   for j,w in enumerate((clean,_bandlimit(clean))) for k in names}
    delta = torch.nn.Parameter((1. if warm else .15)*(gated_bandwidth(clean)-clean))
    optimizer = torch.optim.Adam([delta],lr=.00025)
    best = clean.clone()
    value = float(channel_loss(clean.new_ones(4)))
    best_step = -1
    for step in range(steps+1):
        optimizer.zero_grad()
        edited = project(clean,delta,20.)
        scores = []
        for j,w in enumerate((edited,_bandlimit(edited))):
            for k in names:
                cos = cosine_similarity(targets[k,j],encoders[k].encode_batch(w).flatten(),dim=0)
                scores.append((cos-floors[k])/(1-floors[k]))
        objective = channel_loss(torch.stack(scores))
        loss = objective + (.005 if warm else .1)*multi_resolution_mel_loss(clean,edited,mel)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite paired loss")
        with torch.no_grad():
            selection = objective if warm else loss
            if selection.item() < value and admissible(clean,edited):
                best, best_step, value = edited.detach().clone(),step,selection.item()
        if step < steps:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([delta],2.,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                delta.copy_(project(clean,delta,20.)-clean)
    return best,best_step
