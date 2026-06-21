"""Generate camera-ready figures from aggregated CSV tables."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)


def _styling():
    sns.set_theme(style="whitegrid", palette="colorblind", font="Times New Roman")
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def plot_main_comparison(csv: Path, out: Path):
    df = pd.read_csv(csv)
    _styling()
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    metrics = ["f1_mean", "recall_mean", "fpr_mean", "fnr_mean"]
    labels = ["F1", "Recall", "FPR", "FNR"]
    df = df.sort_values("f1_mean", ascending=False)
    for ax, m, lab in zip(axes, metrics, labels):
        sns.barplot(data=df, x="system", y=m, ax=ax)
        # Error bars via CI
        m_lo = m.replace("_mean", "_ci_lo")
        m_hi = m.replace("_mean", "_ci_hi")
        if m_lo in df.columns:
            xticks = ax.get_xticks()
            yvals = df[m].values
            ylo = df[m_lo].values
            yhi = df[m_hi].values
            ax.errorbar(xticks, yvals, yerr=[yvals - ylo, yhi - yvals],
                        fmt='none', color='black', capsize=2, linewidth=0.7)
        ax.set_title(lab)
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s", out)


def plot_fpr_progression(csv: Path, out: Path):
    df = pd.read_csv(csv)
    _styling()
    fig, ax = plt.subplots(figsize=(6, 4))
    x_col = "gamma" if "gamma" in df.columns else "step"
    hue_col = "step" if "gamma" in df.columns and "step" in df.columns else None
    y_col = "fpr_mean" if "fpr_mean" in df.columns else "fpr"
    sns.lineplot(data=df, x=x_col, y=y_col, hue=hue_col, marker="o", ax=ax)
    ax.axhline(0.10, color="red", linestyle="--", label="Production line (FPR<0.10)")
    ax.set_xlabel("Score gamma" if x_col == "gamma" else "Engineering step")
    ax.set_ylabel("FPR")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s", out)


def plot_poison_robustness(csv: Path, out: Path):
    df = pd.read_csv(csv)
    if "poisoning_rate" not in df.columns:
        raise ValueError(
            "Poison robustness plot requires a CSV with `poisoning_rate`. "
            "Use pgsec.cli.aggregate_poison for Week4 poison outputs."
        )
    y_col = "fnr_mean" if "fnr_mean" in df.columns else "fnr"
    if "attack" in df.columns:
        if (df["attack"] == "ALL").any():
            df = df[df["attack"] == "ALL"].copy()
        else:
            df = (
                df.groupby(["system", "poisoning_rate"], as_index=False)[y_col]
                .mean()
                .sort_values(["system", "poisoning_rate"])
            )
    _styling()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.lineplot(data=df, x="poisoning_rate", y=y_col,
                 hue="system", marker="o", ax=ax)
    ax.set_xlabel("Poisoning rate p")
    ax.set_ylabel("FNR" if y_col == "fnr" else "Mean FNR")
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s", out)


def plot_latency(csv: Path, out: Path):
    df = pd.read_csv(csv)
    _styling()
    fig, ax = plt.subplots(figsize=(6, 4))
    df_m = df.melt(id_vars=["system", "hardware"],
                    value_vars=["p50_ms", "p95_ms", "p99_ms"],
                    var_name="percentile", value_name="latency_ms")
    sns.barplot(data=df_m, x="system", y="latency_ms",
                hue="percentile", ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("")
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s", out)


def plot_obfuscation(csv: Path, out: Path):
    df = pd.read_csv(csv)
    if "extractor" not in df.columns or "f1_mean" not in df.columns:
        raise ValueError("Obfuscation plot requires aggregate_obfuscation output with extractor/f1_mean columns.")
    _styling()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    order = ["rule", "llm", "hybrid"]
    df["extractor"] = pd.Categorical(df["extractor"], categories=order, ordered=True)
    df = df.sort_values("extractor")
    sns.barplot(data=df, x="extractor", y="f1_mean", ax=ax)
    if "f1_ci_lo" in df.columns and "f1_ci_hi" in df.columns:
        xticks = np.arange(len(df))
        yvals = df["f1_mean"].values
        ylo = df["f1_ci_lo"].values
        yhi = df["f1_ci_hi"].values
        ax.errorbar(
            xticks,
            yvals,
            yerr=[yvals - ylo, yhi - yvals],
            fmt="none",
            color="black",
            capsize=2,
            linewidth=0.7,
        )
    ax.set_xlabel("Extractor")
    ax.set_ylabel("F1")
    ax.set_ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    log.info("Saved %s", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True,
                        choices=["main", "fpr_progression", "poison", "latency", "obfuscation"])
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    setup_logging("INFO")
    csv = Path(args.csv)
    out = Path(args.out)
    if args.kind == "main":
        plot_main_comparison(csv, out)
    elif args.kind == "fpr_progression":
        plot_fpr_progression(csv, out)
    elif args.kind == "poison":
        plot_poison_robustness(csv, out)
    elif args.kind == "latency":
        plot_latency(csv, out)
    elif args.kind == "obfuscation":
        plot_obfuscation(csv, out)


if __name__ == "__main__":
    main()
