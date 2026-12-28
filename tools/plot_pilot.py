"""Regenerate the descriptive four-development-speaker plot from saved CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/gpu/development-pilot/analysis"
SUMMARY = pd.read_csv(DATA / "summary_dev.csv").set_index("Condition")
PAIRS = pd.read_csv(DATA / "paired_effects.csv")
CONDITIONS = [
    ("DELTA_e100_snr20", "Additive · 4/4 gates", "#181f5b", "o"),
    ("SF_snr20", "Source-filter · 4/4", "#087d82", "o"),
    ("CTL_Bandwidth_8k", "8 kHz · 2/4", "#ac5420", "^"),
    ("CTL_White_Noise__DELTA_e100_snr20", "White noise · 4/4", "#7d8597", "s"),
    ("CTL_Shaped_Noise__DELTA_e100_snr20", "Shaped noise · 4/4", "#8570a6", "D"),
    ("CTL_MP3__DELTA_e100_snr20", "MP3 · 1/4", "#527846", "v"),
]
COMPARISONS = [
    ("CTL_White_Noise__DELTA_e100_snr20", "pesq_0.10", "White noise (PESQ-matched)"),
    ("CTL_Shaped_Noise__DELTA_e100_snr20", "pesq_0.10", "Shaped noise (PESQ-matched)"),
    ("SF_snr20", "both_nontrivial_and_quality_gated", "Source-filter (both gates)"),
    ("CTL_MP3__DELTA_e100_snr20", "all_pairs", "MP3 (all pairs)"),
    ("CTL_Bandwidth_8k", "all_pairs", "8 kHz bandwidth (all pairs)"),
]


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    for condition, label, color, marker in CONDITIONS:
        row = SUMMARY.loc[condition]
        left.scatter(row.PESQ, row.Norm_Drop_heldout, c=color, marker=marker, s=65, label=label, zorder=4)
    left.axvline(3, color="#b8bcc7", ls="--", lw=1)
    left.axhline(0, color="#b8bcc7", lw=1)
    left.set(xlabel="Mean reference PESQ (higher is better)", ylabel="Held-out normalized drop (higher is better)",
             xlim=(2.95, 4.75), ylim=(-0.021, 0.085), title="A. Quality and held-out transfer")
    left.legend(loc="upper right", fontsize=9, frameon=False)
    selection = PAIRS[(PAIRS.split == "dev") & (PAIRS.cloner_scope == "all") &
                      (PAIRS.metric == "Norm_Drop_heldout") & (PAIRS.method == "DELTA_e100_snr20")]
    for i, (condition, subset, label) in enumerate(COMPARISONS):
        row = selection[(selection.control == condition) & (selection.subset == subset)].iloc[0]
        right.errorbar(row.mean_diff, i, xerr=[[row.mean_diff-row.ci_lo], [row.ci_hi-row.mean_diff]],
                       fmt="o", color="#181f5b", capsize=4, lw=1.5)
    right.set_yticks(range(len(COMPARISONS)), [r[2] for r in COMPARISONS], fontsize=10)
    right.invert_yaxis()
    right.axvline(0, color="#9aa1af", ls="--", lw=1)
    right.set(xlim=(-0.135, 0.125), xlabel="Additive minus comparison (95% speaker bootstrap interval)",
              title="B. Paired held-out effects")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#ebedf0", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Audio Medusa · CUDA development pilot", fontsize=17, weight="bold", y=0.98)
    fig.text(0.5, 0.02, "Four development speakers, one seed, two cloners and two prompts. All five intervals include zero.",
             ha="center", fontsize=10, color="#4e5969")
    fig.tight_layout(rect=(0, 0.075, 1, 0.91), w_pad=3)
    target = ROOT / "results/figures/development_pilot.png"
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
