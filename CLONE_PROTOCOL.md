# Additional YourTTS evaluation

The earlier 30 test-clean speakers and independent calibration speakers are ineligible. Use all remaining test-clean speakers. Per speaker take the lexicographically first utterance with at least 3 s and use its first 48,000 samples for every condition, including the baseline. No substitution based on performance. No claim of disjointness from third-party pretraining.

Use the previously chosen four-step warm start against a quality-gated 8 kHz round trip. Include unmodified audio, raw 8 kHz filtering and PESQ-targeted white noise as controls. Fixed prompt 1 (zero-based), YourTTS English, one paired synthesis seed per speaker across conditions. Use frozen ECAPA and x-vector during optimization. No feedback from synthesis or evaluation.

Primary outcome is the difference in raw cosine drop, warm edit minus gated filter, averaged over WavLM-SV and Resemblyzer and then speakers. Each drop uses the same clean reference for scoring and the same clean clone for subtraction. Positive favors the edit. Report speaker-paired percentile bootstrap uncertainty, two-sided exact sign flips, individual encoders, edit quality, nontriviality and match counts. Include identity returns. No inferential comparisons on post hoc quality subsets. One cloner, one prompt, small samples and short excerpts limit interpretation. Separate from the normalized GPU pilot. No new XTTS experiment.

This protocol reconstructs the interrupted run before any complete clone scores were available. It is a local analysis plan, without external preregistration.
