# Audio Medusa

Can a small change to a voice sample make a clone sound less like its speaker? The tricky part is deciding who gets to judge the resemblance. A perturbation can fool the speaker encoder used to design it and have little effect on a different encoder.

This experiment compares two ways of editing a reference recording. One adds a learned waveform directly. The other uses a source–filter model of speech. Both optimize against ECAPA and x-vector embeddings. WavLM-SV and Resemblyzer score the resulting clones independently.

## Follow-up on ten additional speakers

I tested whether a learned edit could improve on a simple bandwidth filter adjusted to meet the same minimum speech quality. On YourTTS, the learned edit reduced speaker similarity more for **9 of 10 speakers**. The mean extra drop in raw cosine similarity was **0.0328** (paired 95% interval 0.0136–0.0489). The filter preserved more speech quality, scoring 4.42 versus 3.31 PESQ. No control matched quality on all three measures.

The [follow-up study](FOLLOWUP.md) includes the individual scores, protocol and limitations. Run `python tools/check_clones.py` and `python tools/audit_transfer.py` with NumPy and pandas to verify the numbers. This study uses raw cosine differences. The original pilot below uses normalized differences.

## What transferred in the four-speaker GPU pilot?

| Reference edit | PESQ | SNR (dB) | Similarity drop on optimization encoders | Drop on held-out encoders |
| --- | ---: | ---: | ---: | ---: |
| Additive waveform | 3.55 | 28.19 | 0.3130 | 0.0462 |
| Source–filter | 4.48 | 20.03 | 0.0386 | 0.0058 |

The drop measures how far the clone moved away from the speaker, relative to the gap between an unmodified clone and unrelated speakers. A larger drop indicates less resemblance according to that encoder. It isn't a probability of preventing voice cloning.

Across four speakers, all eight edited references passed both quality cutoffs (PESQ ≥ 3 and SNR ≥ 20 dB). The estimated additive advantage over white noise matched on PESQ was **0.0539** on held-out encoders. The 95% speaker bootstrap interval ran from **−0.0096 to 0.1021**, so the comparison is inconclusive. A simple 8 kHz bandwidth control produced a larger mean drop (0.0699) but missed the SNR cutoff for two speakers.

![Quality and speaker similarity across edits and controls](results/figures/development_pilot.png)

The pilot used 13 conditions, two text prompts and two cloning systems (XTTS v2 and YourTTS) per speaker. That gives 208 syntheses, but still only **four independent speakers**. The separate 52-synthesis CUDA check is excluded from the table. No listening test was conducted for these scores.

## Check the results locally

Run these commands from the repository root in a Python 3.11 virtual environment. The analysis reads the saved scores and needs neither a GPU nor model downloads.

```bash
python -m pip install -e .
python tools/verify_scores.py
python -m audio_medusa.analysis --archive results/gpu/development-pilot --output runs/pilot --no-plots
```

The [score checker](tools/verify_scores.py) reconstructs normalized drops from [individual verifier scores](results/gpu/development-pilot/verifier_scores.csv). The [paired comparisons](results/gpu/development-pilot/analysis/paired_effects.csv) report speaker-level uncertainty. To redraw the figure, run `python tools/plot_pilot.py`.

## Running the models

Start with the [experiment settings](configs/fresh_benchmark.json), [optimization loop](src/audio_medusa/training.py) and [benchmark](src/audio_medusa/benchmark.py). Synthesis needs the `audio` and `cloning` extras, FFmpeg with libmp3lame, separately downloaded models and the appropriate permissions for each recording. The [GPU environment](results/gpu/cuda-preflight/requirements-gpu-tested.txt) records the packages used in the run. The [source hash map](results/gpu/source_edits.json) tracks comment and docstring edits since that run.

The older [XTTS archive](results/archive) is a regression fixture. Its reference durations and calibration protocol differ from the pilot. Keep those scores separate.

Speech data comes from [LibriSpeech](https://www.openslr.org/12/) by Panayotov et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The repository contains measurements derived from the recordings. Audio and third-party model weights are excluded. Each model retains its own terms of use.
