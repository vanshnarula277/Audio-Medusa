"""Recompute benchmark summaries directly from archived CSVs without importing torch."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


QUALITY = ["PESQ", "STOI", "SNR_dB", "WER"]
DEFENSE = ["Norm_Drop_seen", "Norm_Drop_heldout", "ASR_seen", "ASR_heldout"]
MATCH_KEYS = ["Speaker", "File", "Seed"]
TRIAL_KEYS = MATCH_KEYS + ["Cloner", "Text"]


def holm_adjust(pvalues, include_missing=False):
    """Return Holm family-wise adjusted p-values in original order."""
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(pvalues, np.nan)
    available = np.flatnonzero(np.isfinite(pvalues))
    order = available[np.argsort(pvalues[available], kind="stable")]
    # In prospective families keep unestimable prespecified comparisons in
    # the multiplicity denominator (equivalent to p=1, reporting NA).
    family_size = len(pvalues) if include_missing else len(order)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        pvalues[order] * (family_size - np.arange(len(order)))))
    return adjusted


def bootstrap(values, seed=0, reps=2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return (np.nan,) * 3
    draws = np.random.default_rng(seed).choice(values, (reps, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *np.quantile(draws, [.025, .975])


def summarize(speakers):
    output = []
    for condition, group in speakers.groupby("Condition"):
        row = {"Condition": condition, "speakers": len(group)}
        for metric in QUALITY + DEFENSE:
            row[metric], row[metric + "_lo"], row[metric + "_hi"] = bootstrap(group[metric])
            row[metric + "_n_speakers"] = int(np.isfinite(group[metric]).sum())
        output.append(row)
    return pd.DataFrame(output)


def condition_rows(df, condition, keys, columns):
    return df.loc[df.Condition.eq(condition), keys + columns]


def comparison_pairs(manifest, prospective):
    for control, meta in manifest["conditions"].items():
        if meta["kind"] == "control":
            for method in ([meta["ref"]] if meta["ref"] else manifest["experiments"]):
                yield method, control, "method_control"
    if prospective:
        methods = manifest["experiments"]
        for method, cfg in methods.items():
            if cfg.get("model_type") == "delta_only":
                for other, other_cfg in methods.items():
                    if other_cfg.get("model_type") == "sf_only":
                        yield method, other, "additive_vs_source_filter"


def quality_pair_subsets(q, comparison, prospective):
    pq = (q.PESQ_method - q.PESQ_control).abs()
    snr = (q.SNR_dB_method - q.SNR_dB_control).abs()
    stoi = (q.STOI_method - q.STOI_control).abs()
    keep = pq.le(.10)
    joint = keep & snr.le(3) & stoi.le(.02)
    subsets = {"pesq_0.10": keep, "joint": joint}
    if prospective:
        gates = (q.PESQ_method.ge(3) & q.PESQ_control.ge(3) &
                 q.SNR_dB_method.ge(20) & q.SNR_dB_control.ge(20))
        subsets["both_quality_gates"] = gates
        if comparison == "additive_vs_source_filter" and "Nontrivial_method" in q:
            subsets["both_nontrivial_and_quality_gated"] = (
                gates & q.Nontrivial_method.eq(True) & q.Nontrivial_control.eq(True))
    return subsets, pq, snr, stoi


def paired_analysis(quality, clones, manifest, split, prospective=False):
    results, matching = [], []
    metrics = DEFENSE[:2] if not prospective else [
        k for k in clones if k in DEFENSE or k.startswith(
            ("Cos_", "Baseline_Rejection_", "New_Rejection_Given_Accepted_"))]
    quality_cols = QUALITY + (["Nontrivial"] if "Nontrivial" in quality else [])
    for method, control, comparison in comparison_pairs(manifest, prospective):
        q1 = condition_rows(quality, method, MATCH_KEYS, quality_cols)
        q2 = condition_rows(quality, control, MATCH_KEYS, quality_cols)
        q = q1.merge(q2, on=MATCH_KEYS, suffixes=("_method", "_control"), validate="one_to_one")
        subsets, pq, snr, stoi = quality_pair_subsets(q, comparison, prospective)
        label = {"split": split, "method": method, "control": control}
        if prospective:
            label["comparison"] = comparison
        matching.append({**label, "pairs": len(q), "pesq_match": int(subsets["pesq_0.10"].sum()),
                         "joint_match": int(subsets["joint"].sum()), "pesq_abs_gap_mean": pq.mean(),
                         "pesq_abs_gap_max": pq.max(), "snr_abs_gap_mean": snr.mean(),
                         "stoi_abs_gap_mean": stoi.mean(),
                         **{key: int(mask.sum()) for key, mask in subsets.items()
                            if key.startswith("both_")}})
        d1 = condition_rows(clones, method, TRIAL_KEYS, metrics)
        d2 = condition_rows(clones, control, TRIAL_KEYS, metrics)
        d = d1.merge(d2, on=TRIAL_KEYS, suffixes=("_method", "_control"), validate="one_to_one")
        samples = {"all_pairs": d}
        samples.update({key: d.merge(q.loc[mask, MATCH_KEYS], on=MATCH_KEYS) for key, mask in subsets.items()})
        for subset, data in samples.items():
            for metric in metrics:
                diff = (data[metric + "_method"] - data[metric + "_control"])
                diff = diff.where(np.isfinite(diff))
                by_speaker = diff.groupby(data.Speaker).mean().dropna()
                mean, lo, hi = bootstrap(by_speaker)
                p = np.nan
                if len(by_speaker) >= 3:
                    p = float(wilcoxon(by_speaker).pvalue) if np.any(by_speaker) else 1.0
                row = {**label, "subset": subset, "metric": metric, "n_speakers": len(by_speaker),
                       "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p}
                if prospective:
                    row.update(n_trial_pairs=int(diff.notna().sum()), n_utterances=int(data.loc[diff.notna(), "File"].nunique()),
                               n_pairs_before_metric_filter=len(data))
                results.append(row)
    return pd.DataFrame(results), pd.DataFrame(matching)


def verifier_analysis(raw, quality, manifest, output):
    """Compute per-verifier comparisons and condition estimates with exact pairing."""
    raw = raw.copy()
    gap = raw.CleanCloneCosine - raw.ImpostorMean
    raw["Norm_Drop_seen"] = ((raw.CleanCloneCosine - raw.ProtectedCloneCosine) /
                             gap.where(gap > 1e-4)).clip(-1, 1.5)
    raw["Cos_drop"] = raw.CleanCloneCosine - raw.ProtectedCloneCosine
    raw["Cos_protected"] = raw.ProtectedCloneCosine
    raw["ASR_seen"] = (raw.ProtectedCloneCosine < raw.Threshold).astype(float)
    raw["Baseline_Rejection_seen"] = (raw.CleanCloneCosine < raw.Threshold).astype(float)
    raw["New_Rejection_Given_Accepted_seen"] = raw.ASR_seen.where(raw.Baseline_Rejection_seen.eq(0))
    # Use the same paired analysis for individual verifier metrics. Rename the
    # generic temporary group aliases on export to avoid mislabeling held-out verifiers.
    pairs, summaries = [], []
    for (cloner, verifier), rows in raw.groupby(["Cloner", "Verifier"]):
        group = rows.Group.iloc[0]
        for split in ("all", "dev", "test"):
            c = rows if split == "all" else rows[rows.Split.eq(split)]
            q = quality if split == "all" else quality[quality.Split.eq(split)]
            if c.empty:
                continue
            metrics = ["Norm_Drop_seen", "Cos_drop", "Cos_protected", "ASR_seen",
                       "Baseline_Rejection_seen", "New_Rejection_Given_Accepted_seen"]
            for condition, trials in c.groupby("Condition"):
                for metric in metrics:
                    by_speaker = trials.groupby("Speaker")[metric].mean().dropna()
                    mean, lo, hi = bootstrap(by_speaker)
                    summaries.append(dict(Cloner=cloner, Verifier=verifier, Group=group, split=split,
                                          Condition=condition, metric=metric, n_trials=int(trials[metric].notna().sum()),
                                          n_speakers=len(by_speaker), mean=mean, ci_lo=lo, ci_hi=hi))
            paired, _ = paired_analysis(q, c, manifest, split, prospective=True)
            pairs.append(paired.assign(Cloner=cloner, Verifier=verifier, Group=group))
    aliases = {"Norm_Drop_seen": "Norm_Drop", "ASR_seen": "ASR", "Cos_drop": "Cosine_Drop",
               "Baseline_Rejection_seen": "Baseline_Rejection",
               "New_Rejection_Given_Accepted_seen": "New_Rejection_Given_Accepted"}
    if pairs:
        paired = pd.concat(pairs, ignore_index=True)
        paired["metric"] = paired.metric.replace(aliases)
        for _, family in paired.groupby(["Cloner", "Verifier", "split", "subset", "metric"]):
            paired.loc[family.index, "holm_p"] = holm_adjust(family.wilcoxon_p, include_missing=True)
        paired.to_csv(output / "paired_effects_by_verifier.csv", index=False)
    table = pd.DataFrame(summaries)
    table["metric"] = table.metric.replace(aliases)
    table.to_csv(output / "summary_by_verifier.csv", index=False)


def plot_tables(summary, speakers, manifest, output, cloner_label, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(manifest["experiments"])
    names = {"DELTA_e100_snr20": "Waveform", "SF_snr20": "Source-filter",
             "RAW_p80_m20_snr20": "Raw STFT", "SMOOTH_p80_m20_snr20": "Smooth STFT",
             "SMOOTH_p80_m20_snr20_clEnc": "Smooth + cloner enc.",
             "CTL_Bandwidth_8k": "8 kHz bandwidth", "CTL_White_Noise__DELTA_e100_snr20": "White noise",
             "CTL_Shaped_Noise__DELTA_e100_snr20": "Shaped noise", "CTL_MP3__DELTA_e100_snr20": "MP3"}
    available = summary.Condition.tolist()
    historical = manifest.get("code_version") == "v6.0" and set(names) <= set(available)
    order = list(names) if historical else [k for k in manifest["conditions"] if k in available]
    if not order:
        return
    for condition in order:
        names.setdefault(condition, condition)
    focus = summary.set_index("Condition").loc[order].reset_index()
    fig, (quality_ax, verifier_ax) = plt.subplots(1, 2, figsize=(13, max(5.4, .43 * len(focus))),
                                                  layout="constrained")
    colors = ["#265f80" if c in methods else "#9d4b26" for c in focus.Condition]
    for row, color in zip(focus.itertuples(), colors):
        if not np.isfinite(row.PESQ) or not np.isfinite(row.Norm_Drop_heldout):
            continue
        quality_ax.errorbar(row.PESQ, row.Norm_Drop_heldout, xerr=[[row.PESQ-row.PESQ_lo], [row.PESQ_hi-row.PESQ]],
                            yerr=[[row.Norm_Drop_heldout-row.Norm_Drop_heldout_lo],
                                  [row.Norm_Drop_heldout_hi-row.Norm_Drop_heldout]], fmt="o", color=color,
                            alpha=.86, capsize=3)
        if names[row.Condition] in {"Waveform", "White noise", "8 kHz bandwidth", "MP3"}:
            quality_ax.annotate(names[row.Condition], (row.PESQ, row.Norm_Drop_heldout),
                                xytext=(7, 7), textcoords="offset points", color=color, fontsize=8)
    quality_ax.axhline(0, color=".7", linewidth=1)
    quality_ax.axvline(3, color=".65", linewidth=1, linestyle="--")
    quality_ax.set(xlabel="Reference quality (PESQ)", ylabel="Held-out normalized clone-similarity drop",
                   title="Quality versus clone-similarity drop")
    from matplotlib.lines import Line2D
    quality_ax.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color="#265f80", label="Optimized methods"),
                               Line2D([0], [0], marker="o", linestyle="", color="#9d4b26", label="Simple controls")],
                      loc="upper right", frameon=False)
    for i, row in enumerate(focus.itertuples()):
        for metric, offset, color in (("Norm_Drop_seen", -.13, "#3978a1"), ("Norm_Drop_heldout", .13, "#d0753d")):
            v, lo, hi = (getattr(row, metric + suffix) for suffix in ("", "_lo", "_hi"))
            if not np.isfinite(v):
                continue
            verifier_ax.errorbar(v, i + offset, xerr=[[v-lo], [hi-v]], fmt="o", color=color, capsize=2,
                                 label=("Seen" if offset < 0 else "Held out") if i == 0 else None)
    verifier_ax.axvline(0, color=".7", linewidth=1)
    verifier_ax.set_yticks(range(len(focus)), [names[c] for c in focus.Condition])
    verifier_ax.invert_yaxis()
    verifier_ax.set(xlabel="Normalized clone-similarity drop", title="Transfer across verifiers")
    verifier_ax.legend(frameon=False)
    fig.suptitle(f"Audio Medusa · {cloner_label} · {speakers.Speaker.nunique()} {split} speakers · 95% speaker-bootstrap intervals")
    fig.savefig(output / f"{split}_benchmark.svg", metadata={"Date": None})
    fig.savefig(output / f"{split}_benchmark.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    distribution_conditions = (["DELTA_e100_snr20", "CTL_White_Noise__DELTA_e100_snr20", "CTL_Bandwidth_8k"]
                               if historical else order)
    for condition in distribution_conditions:
        values = np.sort(speakers.loc[speakers.Condition.eq(condition), "Norm_Drop_heldout"].dropna())
        if not len(values):
            continue
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=names[condition])
    ax.set(xlabel="Per-speaker held-out normalized clone-similarity drop",
           ylabel=f"Fraction of {split} speakers", title=f"Distribution across {split} speakers")
    ax.legend(frameon=False)
    fig.savefig(output / "speaker_distribution.svg", metadata={"Date": None})
    plt.close(fig)


def duration_sensitivity(quality, clones, lengths, output):
    # Historical sensitivity only; this does not compute a new waveform or verifier score.
    method = "DELTA_e100_snr20"
    control = "CTL_White_Noise__" + method
    x = condition_rows(clones[clones.Split.eq("test")], method, TRIAL_KEYS, ["Norm_Drop_heldout"])
    y = condition_rows(clones[clones.Split.eq("test")], control, TRIAL_KEYS, ["Norm_Drop_heldout"])
    paired = x.merge(y, on=TRIAL_KEYS, suffixes=("_method", "_control"), validate="one_to_one")
    paired = paired.merge(lengths[["File", "Source_Seconds"]], on="File", validate="many_to_one")
    rows = []
    for label, data in (("all_test", paired), ("source_at_most_12s", paired[paired.Source_Seconds <= 12])):
        diff = (data.Norm_Drop_heldout_method - data.Norm_Drop_heldout_control).groupby(data.Speaker).mean()
        mean, lo, hi = bootstrap(diff)
        rows.append({"subset": label, "n_utterances": data.File.nunique(), "n_speakers": len(diff),
                     "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p_unadjusted": wilcoxon(diff).pvalue})
    pd.DataFrame(rows).to_csv(output / "duration_sensitivity.csv", index=False)


def analyze(archive, output, plots=True, allow_running=False):
    archive, output = Path(archive), Path(output)
    if archive.resolve() == output.resolve() or archive.resolve() in output.resolve().parents:
        # A new run may contain its own analysis subdirectory, but historic immutable archives may not.
        if not (archive / "run_plan.json").is_file() or output.resolve() == archive.resolve():
            raise ValueError("Choose an analysis destination separate from the archived experiment.")
    quality = pd.read_csv(archive / "protection_individual.csv")
    clones = pd.read_csv(archive / "clone_individual.csv")
    manifest = json.loads((archive / "run_manifest.json").read_text())
    if manifest.get("status", "complete") != "complete" and not (
            allow_running and manifest.get("status") == "running" and "coverage" in manifest):
        raise ValueError("Analysis requires completed benchmark records")
    if "coverage" in manifest and manifest["coverage"]["expected"] != manifest["coverage"]["observed"]:
        raise ValueError("Incomplete benchmark coverage. Resolve failed trials before inferential analysis.")
    for column in QUALITY:
        if column not in quality:
            quality[column] = np.nan
    for column in DEFENSE:
        if column not in clones:
            # An undefined held-out measure stays undefined.
            clones[column] = np.nan
    output.mkdir(parents=True, exist_ok=True)
    prospective = (archive / "run_plan.json").is_file()
    paired_all, matching_all, quality_rates, outcomes = [], [], [], []
    cloner_groups = {"all": clones}
    if clones.Cloner.nunique() > 1:
        cloner_groups.update(dict(tuple(clones.groupby("Cloner"))))
    for split in ("all", "dev", "test"):
        q = quality if split == "all" else quality[quality.Split.eq(split)]
        if q.empty:
            continue
        group = ["Condition", "Speaker"]
        matched = q.assign(pesq_gate=q.PESQ.ge(3), snr_gate=q.SNR_dB.ge(20),
                           both=q.PESQ.ge(3) & q.SNR_dB.ge(20))
        rates = matched.groupby("Condition")[["pesq_gate", "snr_gate", "both"]].agg(["count", "sum", "mean"])
        rates.columns = ["_".join(c) for c in rates.columns]
        quality_rates.append(rates.reset_index().assign(split=split))
        if "Selection" in q:
            methods = q[q.Condition.isin(manifest["experiments"])].copy()
            methods["identity_fallback"] = methods.Selection.eq("fallback_identity")
            methods["identity_selected"] = methods.Selection.eq("identity_selected")
            methods["nontrivial_quality_pass"] = methods.Nontrivial_Gate_Pass.eq(True)
            methods["nontrivial_quality_fail"] = methods.Nontrivial.eq(True) & ~methods.Quality_Gate_Pass.eq(True)
            methods["identity_output"] = ~methods.Nontrivial.eq(True)
            flags = ["identity_fallback", "identity_selected", "identity_output",
                     "nontrivial_quality_pass", "nontrivial_quality_fail"]
            counts = methods.groupby("Condition")[flags].agg(["sum", "mean"])
            counts.columns = ["_".join(col) for col in counts.columns]
            counts["n_trials"] = methods.groupby("Condition").size()
            outcomes.append(counts.reset_index().assign(split=split))
        for name, all_clones in cloner_groups.items():
            c = all_clones if split == "all" else all_clones[all_clones.Split.eq(split)]
            if c.empty:
                continue
            folder = output if name == "all" else output / f"cloner-{name}"
            folder.mkdir(exist_ok=True)
            speakers = q.groupby(group)[QUALITY].mean().join(c.groupby(group)[DEFENSE].mean()).reset_index()
            speakers.to_csv(folder / f"speaker_scores_{split}.csv", index=False)
            summary = summarize(speakers)
            summary.to_csv(folder / f"summary_{split}.csv", index=False)
            if plots and split == ("test" if "test" in quality.Split.values else "all"):
                label = ", ".join(sorted(c.Cloner.unique()))
                plot_tables(summary, speakers, manifest, folder, label, split)
            paired, matching = paired_analysis(q, c, manifest, split, prospective=prospective)
            if not paired.empty:
                paired_all.append(paired.assign(cloner_scope=name))
            if not matching.empty and name == "all":
                matching_all.append(matching)
    if paired_all:
        paired = pd.concat(paired_all, ignore_index=True)
        for _, family in paired.groupby(["split", "subset", "metric", "cloner_scope"]):
            paired.loc[family.index, "holm_p"] = holm_adjust(family.wilcoxon_p, include_missing=prospective)
        paired.to_csv(output / "paired_effects.csv", index=False)
    if matching_all:
        pd.concat(matching_all, ignore_index=True).to_csv(output / "quality_matching.csv", index=False)
    pd.concat(quality_rates, ignore_index=True).to_csv(output / "quality_constraints.csv", index=False)
    if outcomes:
        pd.concat(outcomes, ignore_index=True).to_csv(output / "perturbation_outcomes.csv", index=False)
    if prospective and (archive / "verifier_scores.csv").exists():
        verifier_analysis(pd.read_csv(archive / "verifier_scores.csv"), quality, manifest, output)
    duration_manifest = Path(__file__).resolve().parents[2] / "data/historical_reference_lengths.csv"
    if manifest.get("code_version") == "v6.0" and manifest.get("n_files") == 60 and duration_manifest.exists():
        duration_sensitivity(quality, clones, pd.read_csv(duration_manifest), output)
    return {"quality_rows": len(quality), "clone_rows": len(clones), "cloners": sorted(clones.Cloner.unique()),
            "speakers": int(quality.Speaker.nunique())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/archive/completed_30_speaker"))
    parser.add_argument("--output", type=Path, default=Path("runs/reanalysis"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    print(json.dumps(analyze(args.archive, args.output, plots=not args.no_plots), indent=2))


if __name__ == "__main__":
    main()
