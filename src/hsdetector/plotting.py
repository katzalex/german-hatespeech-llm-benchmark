"""
plotting.py — Publication-grade 300-DPI figures for the HSDetector benchmark.

Generates:
  1. ``model_s_score_benchmark.png``      : Cross-challenge S-Score benchmark
     (Fine-Tuned gBERT vs. Local Ollama Gemma 3 4B/12B & Qwen2.5-VL 7B).
  2. ``threshold_and_abstention.png``     : Vectorized S-Score threshold sweep
     + inference-time selective abstention risk-coverage trade-off.
  3. ``prompt_ab_and_corpus_strategy.png``: Gemma 3 4B Few-Shot A/B ablation
     (12-shot vs. 14-shot hard negatives, n=2,000) + Challenge 1–3 class-ratio
     domain adaptation overview.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .metrics import (  # noqa: E402
    compute_selective_abstention_curve,
    find_optimal_s_score_threshold,
)
from .preprocessing import get_project_root  # noqa: E402


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_model_s_score_benchmark(summary_csv: Path, out_path: Path) -> Path:
    df = pd.read_csv(summary_csv)
    df["Label"] = df["model_name"] + "\n(" + df["challenge"] + ", " + df["class_balance"] + ")"
    df = df.sort_values("s_score", ascending=True)

    palette = {
        "Fine-Tuned Encoder": "#2980b9",
        "Local LLM (Ollama)": "#c0392b",
    }
    colors = [palette.get(p, "#34495e") for p in df["paradigm"]]

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    bars = ax.barh(df["Label"], df["s_score"], color=colors, height=0.62, edgecolor="#222222", linewidth=0.6)
    ax.set_xlim(0.0, 0.96)
    ax.set_xlabel("Challenge Objective: S-Score = 0.5 · (MCC_norm + F2) ↑")
    ax.set_title("Multi-Paradigm German Hate-Speech Benchmark (Team Grün — 1st Place / 5 Teams)", pad=32)

    for bar, (_, row) in zip(bars, df.iterrows()):
        extra = f"  (Recall={row['recall']:.2f})" if pd.notna(row["recall"]) else ""
        ax.text(
            bar.get_width() + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['s_score']:.4f}{extra}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2980b9", edgecolor="#222222", label="Fine-Tuned German Encoder (gBERT)"),
        Patch(facecolor="#c0392b", edgecolor="#222222", label="Few-Shot Local LLM (Ollama)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_threshold_and_abstention(out_path: Path, seed: int = 42) -> Path:
    """
    Illustrate leak-free validation S-Score threshold calibration and
    inference-time selective abstention on a realistic 2,000-sample imbalanced
    moderation score distribution (18% positive rate, matching Challenge 3).
    """
    rng = np.random.default_rng(seed)
    n_neg, n_pos = 1640, 360  # 82/18 Challenge 3 prior
    neg_logits = rng.normal(-1.55, 1.15, size=n_neg)
    pos_logits = rng.normal(1.25, 1.25, size=n_pos)
    logits = np.concatenate([neg_logits, pos_logits])
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_true = np.concatenate([np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)])

    best_tau, best_s, curve_df = find_optimal_s_score_threshold(y_true, probs)
    abstain_df = compute_selective_abstention_curve(
        y_true,
        probs,
        threshold=best_tau,
        abstain_fractions=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))

    # Left panel: S-Score, F2, Precision & Recall vs Threshold
    axes[0].plot(curve_df["threshold"], curve_df["s_score"], color="#8e44ad", linewidth=2.4, label="S-Score ↑")
    axes[0].plot(curve_df["threshold"], curve_df["f2"], color="#e67e22", linewidth=1.8, linestyle="--", label="F2-Score (Recall-weighted)")
    axes[0].plot(curve_df["threshold"], curve_df["precision"], color="#27ae60", linewidth=1.4, alpha=0.8, label="Precision")
    axes[0].plot(curve_df["threshold"], curve_df["recall"], color="#c0392b", linewidth=1.4, alpha=0.8, label="Recall")
    axes[0].axvline(best_tau, color="#2c3e50", linestyle=":", linewidth=1.4)
    axes[0].scatter([best_tau], [best_s], color="#8e44ad", s=65, zorder=5, label=f"Optimal τ={best_tau:.2f} (S={best_s:.3f})")
    axes[0].set_xlabel("Decision Threshold τ")
    axes[0].set_ylabel("Metric Score")
    axes[0].set_ylim(0.0, 1.04)
    axes[0].set_title("Validation S-Score Threshold Calibration (82/18 Prior)", pad=10)
    axes[0].legend(loc="lower left", frameon=True, fontsize=8.8)

    # Right panel: Selective Abstention Risk-Coverage Curve (strictly label-free at inference)
    ax_l = axes[1]
    c_s = "#2980b9"
    c_e = "#c0392b"
    l1 = ax_l.plot(
        abstain_df["abstain_fraction"] * 100.0,
        abstain_df["s_score"],
        marker="o",
        color=c_s,
        linewidth=2.2,
        label="Selective S-Score ↑",
    )
    ax_l.set_xlabel("Abstention Budget Routed to Human Review (%)")
    ax_l.set_ylabel("S-Score on Auto-Moderated Subset", color=c_s)
    ax_l.tick_params(axis="y", labelcolor=c_s)
    ax_l.axvline(15.0, color="#7f8c8d", linestyle="--", linewidth=1.1, label="15% Abstention Cap")

    ax_r = ax_l.twinx()
    l2 = ax_r.plot(
        abstain_df["abstain_fraction"] * 100.0,
        abstain_df["error_rate"] * 100.0,
        marker="s",
        color=c_e,
        linestyle="--",
        linewidth=2.2,
        label="Auto-Moderation Error Rate (%) ↓",
    )
    ax_r.set_ylabel("Error Rate (%)", color=c_e)
    ax_r.tick_params(axis="y", labelcolor=c_e)
    ax_r.grid(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_l.legend(lines, labels, loc="center right", frameon=True, fontsize=9)
    ax_l.set_title("Inference-Time Uncertainty Abstention (Label-Free Margin |p − τ|)", pad=10)

    fig.suptitle("Calibration & Human-in-the-Loop Abstention Diagnostics", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_prompt_ab_and_corpus_strategy(ablation_csv: Path, out_path: Path) -> Path:
    df_ab = pd.read_csv(ablation_csv)
    metrics_cols = ["accuracy", "precision", "recall", "f1", "f2", "mcc_norm", "s_score"]
    pretty = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "f2": "F2",
        "mcc_norm": "MCC_norm",
        "s_score": "S-Score",
    }
    melted = df_ab.melt(
        id_vars=["prompt_variant"],
        value_vars=metrics_cols,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(pretty)
    melted["Prompt"] = melted["prompt_variant"].map(
        {
            "gemma3_4b_12shot": "12-Shot Baseline",
            "gemma3_4b_14shot_hard_negatives": "14-Shot (+2 Hard Negatives)",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.45, 1.0]})

    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Prompt",
        palette=["#95a5a6", "#c0392b"],
        ax=axes[0],
    )
    axes[0].set_ylim(0.50, 0.90)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Score (Challenge 2, n = 2,000)")
    axes[0].set_title("Gemma 3 4B Prompt A/B Test: Adding Hard Negatives", pad=10)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.3f", padding=2, fontsize=8, rotation=0)
    axes[0].legend(title="Few-Shot Prompt", loc="upper right", frameon=True, fontsize=9)

    # Right panel: Challenge 1–3 target class-ratio adaptation (Alexander's Section 3.1)
    challenges = ["Challenge 1\n(General)", "Challenge 2\n(Balanced)", "Challenge 3\n(Gaming)"]
    non_hate = np.array([60.0, 50.0, 82.0])
    hate = np.array([40.0, 50.0, 18.0])

    axes[1].bar(challenges, non_hate, label="Non-Hate (0)", color="#3498db", width=0.52)
    axes[1].bar(challenges, hate, bottom=non_hate, label="Hate Speech (1)", color="#e74c3c", width=0.52)
    for idx, (nh, h) in enumerate(zip(non_hate, hate)):
        axes[1].text(idx, nh / 2, f"{nh:.0f}%", ha="center", va="center", color="white", fontweight="bold")
        axes[1].text(idx, nh + h / 2, f"{h:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    axes[1].set_ylim(0, 122)
    axes[1].set_ylabel("Target Class Distribution (%)")
    axes[1].set_title("Domain-Adaptive Multi-Corpus Sampling", pad=10)
    axes[1].legend(loc="upper center", ncol=2, frameon=True, fontsize=9)

    fig.suptitle("Prompt Engineering Impact & Multi-Corpus Domain Shift Adaptation", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path, out_dir: Path) -> List[Path]:
    _configure_style()
    return [
        plot_model_s_score_benchmark(
            results_dir / "challenge_benchmark_summary.csv",
            out_dir / "model_s_score_benchmark.png",
        ),
        plot_threshold_and_abstention(out_dir / "threshold_and_abstention.png"),
        plot_prompt_ab_and_corpus_strategy(
            results_dir / "gemma3_4b_challenge2_ablation.csv",
            out_dir / "prompt_ab_and_corpus_strategy.png",
        ),
    ]


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Generate HSDetector 300-DPI benchmark figures.")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--out-dir", type=Path, default=root / "assets")
    args = parser.parse_args(argv)

    paths = generate_all_figures(args.results_dir, args.out_dir)
    for p in paths:
        print(f"Saved figure -> {p}")


if __name__ == "__main__":
    cli_main()
