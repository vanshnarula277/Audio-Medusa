# Can a learned edit beat a simple filter?

The original four-speaker result looked strongest on the two speaker encoders used in optimization. I rechecked it at speaker level, built a filter that must meet the same quality requirements, and evaluated a revised edit on ten additional speakers.

## Rechecking the original results

| Study | Normalized drop, additive | Control | Drop, control | Paired difference and 95% interval |
| --- | ---: | --- | ---: | --- |
| GPU pilot, 4 speakers | 0.0462 | PESQ-matched white noise | −0.0077 | +0.0539 [−0.0096, 0.1021] |
| GPU pilot, 4 speakers | 0.0462 | 8 kHz round trip | 0.0699 | −0.0237 [−0.1215, 0.0740] |
| Earlier test, 20 speakers | 0.1550 | 8 kHz round trip | 0.1476 | +0.0074 [−0.0664, 0.0848] |

The pilot additive drop averaged **0.3130** on ECAPA and x-vector. The held-out mean of **0.0462** hides a disagreement. On YourTTS, Resemblyzer gave +0.1007 and WavLM-SV gave −0.0332. Even the raw cosine drop shrank from 0.0882 on the optimization encoders to 0.0124 on the held-out pair.

Matching PESQ alone left a large SNR difference. In the pilot, white noise averaged 39.04 dB and the edit averaged 28.19 dB. Four of four pairs matched within 0.10 PESQ. Zero also matched within 3 dB SNR and 0.02 STOI. In the older experiment additive beat the filter on only 8 of 20 speakers. The edit had much lower PESQ (2.13 versus 3.69), although its SNR was higher (22.28 versus 17.15 dB). Calibration, reference handling and cloners differ across studies. The numbers should stay separate.

## The quality control

The raw control resamples 16 kHz speech to 8 kHz, then back to 16 kHz. The [constrained filter](src/audio_medusa/transfer.py) retains that output if it passes. Otherwise it reduces the residual to fit the SNR budget, then tries decreasing fractions of it until PESQ also passes. If no edit is feasible, the output stays unchanged and counts as a failed edit.

Across the same [60 full recordings](results/followup/full_references.csv) from 30 speakers, the raw filter passed on **20/60** and the constrained one on **60/60** (PESQ ≥ 3, SNR ≥ 20 dB and relative RMS > 0.00001). Mean PESQ rose from 3.63 to 4.40, mean SNR from 16.82 to 21.12 dB. These are reference quality measurements. Blending clean audio back in can also restore identifying characteristics.

## A separate transfer experiment

The [analysis plan](CLONE_PROTOCOL.md) defines ten remaining LibriSpeech test-clean speakers outside the previous 30 and the calibration set. Third-party model pretraining overlap is unknown. I used the first three seconds of the first eligible utterance in lexical order. Each speaker has five conditions and one common synthesis seed, for 50 YourTTS outputs. No audio or weights are distributed.

An early short development attempt tended to select unchanged audio. The revised edit starts from the constrained filter and takes four Adam steps. For ECAPA and x-vector it compares each edited waveform to its clean counterpart on both the original channel and an 8 kHz round trip. A smooth maximum emphasizes the least affected encoder/channel combination. The objective includes a multi-resolution mel penalty during optimization. Among feasible candidates, the encoder objective chooses the edit. Scoring uses neither of those training encoders.

The metric here is **raw cosine drop**. For each held-out encoder, compare the clean recording with the clone made from a clean reference, then subtract its cosine similarity to the clone made from an edited reference. Average over the two encoders within each speaker, then equally over speakers. These units differ from the normalized historical scores.

| Reference | PESQ | SNR (dB) | STOI | Passed both | WavLM-SV drop | Resemblyzer drop | Mean drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw filter | 3.807 | 20.53 | 0.9982 | 3/10 | 0.0129 | 0.0283 | 0.0206 |
| Constrained filter | 4.418 | 22.32 | 0.9988 | 10/10 | 0.0014 | 0.0090 | 0.0052 |
| Four-step edit | 3.306 | 22.27 | 0.9892 | 10/10 | 0.0290 | 0.0469 | 0.0380 |
| PESQ-targeted white noise | 3.322 | 36.64 | 0.9908 | 10/10 | 0.0005 | 0.0095 | 0.0050 |

![Learned edit versus the constrained filter, paired by speaker](results/followup/paired.png)

The edit increased raw cosine drop relative to the constrained filter for **9 of 10 speakers**. The mean difference was **+0.0328** (95% interval **0.0136 to 0.0489**, exact two-sided p = 0.0117). For speaker 8463 it moved in the opposite direction by 0.0354. The optimizer selected step three for three speakers and step four for seven. The filter left three already-acceptable raw outputs intact, so the 50 syntheses correspond to 47 distinct output hashes.

The two methods met the same thresholds, but speech quality differed considerably. The filter scored 1.11 PESQ points higher on average. White noise met the PESQ tolerance for 10/10 but used much less noise energy. **No comparator jointly matched the learned edit on all three quality measures for any speaker.** The experiment supports a trade-off on this prompt and model. It does not establish superiority at equal quality or show that a human listener would notice a difference.

The interval is a paired percentile bootstrap with 10,000 draws of speakers and seed 42. The two-sided sign-flip test enumerates 1,024 sign combinations under a symmetric null. Descriptive comparisons to the other controls are exploratory. There was one prompt, one synthesis per condition per speaker and one cloner. No XTTS, word error rate or listening evaluation was run for this follow-up. The trial cannot establish protection against voice cloning.

## Reproduce the analysis

For the saved evidence, run from the project root with NumPy and pandas.

```bash
python tools/audit_transfer.py
python tools/check_clones.py
python tools/plot_transfer.py  # also needs matplotlib
```

[Per-recording scores](results/followup/clone_scores.csv) include the paired synthesis seeds, reference and output hashes and the selected step. [The environment record](results/followup/synthesis.json) contains the prompt, YourTTS fingerprints and package versions. The local path entries in Coqui's config.json change on installation. The weight and speaker files were checked against the prior pilot, as were the four verifier checkpoints. Audio hashes describe the actual files from this run. Timestamps in WAV headers and platform-dependent numerical operations can change file hashes between executions.

## Rebuild the recordings privately

Use a separate Linux environment with Python 3.12, FFmpeg, a C compiler and the audio and cloning dependencies in pyproject.toml. Match the recorded CPU package versions, including torch and torchaudio 2.8.0, SpeechBrain 1.1.1, Coqui TTS 0.28.0, HyperPyYAML 1.2.3 and ruamel.yaml 0.18.16. Install the project with `python -m pip install -e '.[audio,cloning]'` using version constraints as appropriate. This is a run record, not a portable dependency lock. Use only recordings and models you have permission to use under their respective terms.

```bash
python scripts/prepare_librispeech.py --archive /path/to/test-clean.tar.gz
python tools/reference_study.py --controls
python tools/reference_study.py /path/to/test-clean.tar.gz
python tools/clone_unseen.py
python tools/check_clones.py runs/unseen
```

Use a fresh runs/unseen folder. This keeps the audio private in a Git-ignored directory and leaves the archived scores unchanged. The [original experiment](README.md) gives data credits and the earlier GPU setup.
