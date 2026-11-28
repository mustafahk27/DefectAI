"""
analyze_results.py  (Moiz's script)
Loads all metrics CSVs and produces:
  1. Robustness summary table (mAP50 per model × degradation × level)
  2. Per-class mAP50 comparison across models
  3. Degradation drop % relative to clean test
  4. Saves everything to results/plots/

Usage:
    python scripts/analyze_results.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS  = ["M1", "M2", "M3"]
DEGS    = ["brightness", "blur", "noise", "jpeg"]
LEVELS  = [1, 2, 3]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

OUT_DIR = Path("results/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_all():
    frames = {}
    for mid in ["B0"] + MODELS:
        p = Path(f"results/metrics/{mid}_metrics.csv")
        if p.exists():
            frames[mid] = pd.read_csv(p).set_index("split")
    return frames


# ── 1. Robustness curves (mAP50 vs level, one plot per degradation) ──────────
def plot_robustness(frames):
    colors = {"M1": "#2196F3", "M2": "#FF9800", "M3": "#4CAF50"}
    for deg in DEGS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for mid in MODELS:
            if mid not in frames:
                continue
            df = frames[mid]
            vals, xs = [], []
            for lvl in LEVELS:
                key = f"{deg}_L{lvl}"
                if key in df.index:
                    vals.append(df.loc[key, "mAP50"])
                    xs.append(lvl)
            if not vals:
                continue
            # Clean baseline dashed
            if "test" in df.index:
                clean = df.loc["test", "mAP50"]
                ax.axhline(clean, color=colors[mid], linestyle="--", alpha=0.4,
                           label=f"{mid} clean ({clean:.3f})")
            ax.plot(xs, vals, marker="o", color=colors[mid],
                    linewidth=2, markersize=6, label=f"{mid}")

        ax.set_xlabel("Severity level", fontsize=11)
        ax.set_ylabel("mAP@0.5", fontsize=11)
        ax.set_title(f"Robustness under {deg}", fontsize=13, fontweight="bold")
        ax.set_xticks(LEVELS)
        ax.set_xticklabels(["L1 (mild)", "L2 (medium)", "L3 (severe)"])
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        path = OUT_DIR / f"robustness_{deg}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


# ── 2. Per-class mAP50 bar chart ─────────────────────────────────────────────
def plot_per_class(frames):
    fig, ax = plt.subplots(figsize=(11, 5))
    n_models  = len([m for m in ["B0"] + MODELS if m in frames])
    n_classes = len(CLASSES)
    bar_w     = 0.18
    x         = np.arange(n_classes)
    colors    = {"B0": "#9E9E9E", "M1": "#2196F3", "M2": "#FF9800", "M3": "#4CAF50"}

    for i, mid in enumerate([m for m in ["B0"] + MODELS if m in frames]):
        df = frames[mid]
        if "test" not in df.index:
            continue
        vals = []
        for cls in CLASSES:
            col = f"mAP50_{cls}"
            vals.append(float(df.loc["test", col]) if col in df.columns else 0.0)
        offset = (i - n_models / 2 + 0.5) * bar_w
        bars = ax.bar(x + offset, vals, bar_w, label=mid, color=colors.get(mid, "#607D8B"), alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=9)
    ax.set_ylabel("mAP@0.5", fontsize=11)
    ax.set_title("Per-class mAP@0.5 on clean test split", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / "per_class_map50.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ── 3. Degradation drop table ─────────────────────────────────────────────────
def print_drop_table(frames):
    rows = []
    for mid in MODELS:
        if mid not in frames:
            continue
        df = frames[mid]
        if "test" not in df.index:
            continue
        clean = df.loc["test", "mAP50"]
        for deg in DEGS:
            key = f"{deg}_L3"
            if key not in df.index:
                continue
            worst = df.loc[key, "mAP50"]
            drop  = (clean - worst) / clean * 100
            rows.append({"Model": mid, "Degradation": deg, "Clean": round(clean, 3),
                         "L3": round(worst, 3), "Drop%": round(drop, 1)})
    if rows:
        tbl = pd.DataFrame(rows)
        print("\n── Degradation drop at L3 (worst severity) ──")
        print(tbl.to_string(index=False))
        tbl.to_csv(OUT_DIR / "degradation_drop_table.csv", index=False)
        print(f"\n  Saved {OUT_DIR}/degradation_drop_table.csv")


# ── 4. Overall summary bar ────────────────────────────────────────────────────
def plot_summary_bars(frames):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    models_avail = [m for m in ["B0"] + MODELS if m in frames
                    and "test" in frames[m].index]
    colors = ["#9E9E9E", "#2196F3", "#FF9800", "#4CAF50"]

    for ax, metric, label in zip(axes,
                                  ["mAP50",   "mAP50_95"],
                                  ["mAP@0.5", "mAP@0.5:0.95"]):
        vals = [frames[m].loc["test", metric] for m in models_avail]
        bars = ax.bar(models_avail, vals,
                      color=[colors[["B0","M1","M2","M3"].index(m)] for m in models_avail],
                      alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"{label} — clean test split", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Model comparison", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = OUT_DIR / "model_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


if __name__ == "__main__":
    frames = load_all()
    if not frames:
        print("[ERROR] No metrics CSVs found in results/metrics/. Run evaluate.py first.")
        exit(1)

    print(f"[INFO] Loaded metrics for: {list(frames.keys())}")
    print("[INFO] Generating plots ...")
    plot_robustness(frames)
    plot_per_class(frames)
    plot_summary_bars(frames)
    print_drop_table(frames)
    print(f"\n[INFO] All plots saved to {OUT_DIR}/")
