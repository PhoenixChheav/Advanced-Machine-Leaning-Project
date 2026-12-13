"""
visual.py - for generating the visualization needed for paper, that read data from results
read from results/baseline.json    data from baseline.py
read from results/eval_final_predictions.csv columns: set, truth, pred, output

writes figures/fig_isot_accuracy.png        accuracy on the 3 ISOT text versions, baseline vs verifier
write figures/fig_fever_confusion.png       FEVER confusion matrix of the verifier
print table I (ISOT) and Table II (FEVER per class) and Table III (confusion matrix)
use that output result to check against eval_final.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")                       # draw to files, no window needed
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError:
    sys.exit("matplotlib is not installed. Run:  pip install matplotlib   and then run this script again.")

# --- Colours: two categorical hues (checked for colour-blind safety) plus one blue ramp ---
BLUE, ORANGE = "#257de0", "#f47230"            # baseline = blue circles, verifier = orange squares
INK, INK2 = "#191919", "#666666"               # text colours
GRID, AXIS = "#e7e7e7", "#c2c2c2"              # hairline grid and axis lines
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]   # light -> dark ramp

VERSIONS = ["original", "no_cues", "no_style"]
VERSION_LABELS = ["Original", "No cues", "No style"]
FEVER_LABELS = ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"]
NICE = {"SUPPORTED": "Supported", "REFUTED": "Refuted", "NOT ENOUGH INFO": "Not enough\ninfo", "NONE": "No\nverdict"}

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.8, "savefig.dpi": 300, "figure.dpi": 150,
})


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for an accuracy of k correct out of n."""
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_dir}/{name}.png and .pdf")


# ---------------------------------------------------------------------------
# Figure 1: ISOT accuracy by text version
# ---------------------------------------------------------------------------

def fig_isot(base, ver, out_dir):
    """base and ver: {version: (correct, total)}. Dots = accuracy, bars = 95% Wilson interval."""
    x = np.arange(len(VERSIONS))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    series = [("TF-IDF baseline", BLUE, "o", base, -0.05), ("LoRA verifier", ORANGE, "s", ver, 0.05)]
    lows = []
    for name, colour, marker, data, off in series:
        acc = np.array([data[v][0] / data[v][1] for v in VERSIONS])
        ci = np.array([wilson(*data[v]) for v in VERSIONS])
        lows.append(ci[:, 0].min())
        ax.errorbar(x + off, acc, yerr=[acc - ci[:, 0], ci[:, 1] - acc], color=colour, marker=marker,
                    ms=5, lw=1.5, elinewidth=1, capsize=2, mec="white", mew=0.8, label=name)
        # value label at the right end of each line (text stays in the normal text colour)
        ax.annotate(f"{acc[-1]:.3f}", (x[-1] + off, acc[-1]), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)

    ymin = math.floor((min(lows) - 0.005) * 50) / 50           # round down to a multiple of 0.02
    ax.set_ylim(ymin, 1.0)
    ax.set_yticks(np.arange(ymin, 1.0001, 0.02))
    ax.set_yticklabels([f"{t:.2f}" for t in np.arange(ymin, 1.0001, 0.02)])
    ax.set_xlim(-0.4, len(VERSIONS) - 1 + 0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(VERSION_LABELS)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Text version of the held-out ISOT articles")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=7, handlelength=1.6)
    ax.text(0.99, 0.02, f"y-axis starts at {ymin:.2f}", transform=ax.transAxes, ha="right", fontsize=6, color=INK2)
    save(fig, out_dir, "fig_isot_accuracy")


# ---------------------------------------------------------------------------
# Figure 2: FEVER confusion matrix
# ---------------------------------------------------------------------------

def fig_confusion(cm, cols, out_dir):
    """cm: counts, rows = true label (FEVER_LABELS), columns = predicted label (cols)."""
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)       # share of each true class
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    ax.pcolormesh(share, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
    ax.set_xlim(0, cm.shape[1])
    ax.set_ylim(cm.shape[0], 0)                                     # first row at the top
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "white" if share[i, j] > 0.55 else INK
            ax.text(j + 0.5, i + 0.42, f"{cm[i, j]}", ha="center", va="center", fontsize=9, fontweight="bold", color=colour)
            ax.text(j + 0.5, i + 0.70, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=6.5, color=colour)
    ax.set_xticks(np.arange(cm.shape[1]) + 0.5)
    ax.set_xticklabels([NICE[c] for c in cols], fontsize=7)
    ax.set_yticks(np.arange(cm.shape[0]) + 0.5)
    ax.set_yticklabels([NICE[c] for c in FEVER_LABELS], fontsize=7)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted verdict (shading = share of each true class)", fontsize=7)
    ax.set_ylabel("True label", fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out_dir, "fig_fever_confusion")


# ---------------------------------------------------------------------------
# Main: read the files, print the table numbers, draw the figures
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--tag", default="final", help="reads results/eval_<tag>_predictions.csv")
    ap.add_argument("--baseline-n", type=int, default=7481, help="number of held-out ISOT articles the baseline was scored on")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    # --- baseline.json: accuracy per version ---
    bpath = os.path.join(args.results_dir, "baseline.json")
    if not os.path.exists(bpath):
        bpath = os.path.join(args.results_dir, "baseline_final.json")
    if not os.path.exists(bpath):
        sys.exit(f"Cannot find baseline.json in {args.results_dir}/. Run baseline.py first.")
    with open(bpath) as f:
        bj = json.load(f)
    base = {v: (int(round(bj[v]["accuracy"] * args.baseline_n)), args.baseline_n) for v in VERSIONS}

    # --- predictions csv: the verifier's answers ---
    cpath = os.path.join(args.results_dir, f"eval_{args.tag}_predictions.csv")
    if not os.path.exists(cpath):
        sys.exit(f"Cannot find {cpath}. Run evaluate.py first, or pass --tag with the name you used.")
    df = pd.read_csv(cpath)
    for col in ("set", "truth", "pred"):
        if col not in df.columns:
            sys.exit(f"{cpath} has no '{col}' column. Columns found: {list(df.columns)}")
    df["pred"] = df["pred"].fillna("NONE")                           # a missing verdict counts as wrong

    ver = {}
    for v in VERSIONS:
        d = df[df["set"] == f"isot_{v}"]
        if d.empty:
            sys.exit(f"No rows for set 'isot_{v}'. Sets found: {sorted(df['set'].unique())}")
        ver[v] = (int((d["truth"] == d["pred"]).sum()), len(d))

    # --- Table I: ISOT ---
    print("\nTABLE I. ISOT held-out accuracy (95% Wilson interval)")
    print(f"{'version':10s} {'baseline':>9s} {'(n)':>7s} {'verifier':>9s} {'(n)':>6s}")
    for v in VERSIONS:
        print(f"{v:10s} {base[v][0] / base[v][1]:9.4f} {base[v][1]:7d} {ver[v][0] / ver[v][1]:9.4f} {ver[v][1]:6d}")
    for name, d in (("baseline", base), ("verifier", ver)):
        o = d["original"][0] / d["original"][1]
        for v in ("no_cues", "no_style"):
            print(f"drop {name} original -> {v}: {100 * (o - d[v][0] / d[v][1]):.2f} points")
    print("verifier 95% interval, original:", "%.4f-%.4f" % wilson(*ver["original"]),
          "| no_cues:", "%.4f-%.4f" % wilson(*ver["no_cues"]))

    # --- FEVER confusion matrix and per-class scores ---
    fev = df[df["set"] == "fever"]
    if fev.empty:
        sys.exit(f"No rows for set 'fever'. Sets found: {sorted(df['set'].unique())}")
    cols = FEVER_LABELS + (["NONE"] if (~fev["pred"].isin(FEVER_LABELS)).any() else [])
    pred = fev["pred"].where(fev["pred"].isin(FEVER_LABELS), "NONE")
    cm = np.array([[int(((fev["truth"] == t) & (pred == p)).sum()) for p in cols] for t in FEVER_LABELS])

    print(f"\nTABLE II. FEVER per class (n = {len(fev)}, accuracy = {np.trace(cm[:, :3]) / len(fev):.4f})")
    print(f"{'class':16s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'support':>8s}")
    f1s = []
    for i, c in enumerate(FEVER_LABELS):
        tp, col_sum, row_sum = cm[i, i], cm[:, i].sum(), cm[i, :].sum()
        p = tp / col_sum if col_sum else 0.0
        r = tp / row_sum if row_sum else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        f1s.append(f1)
        print(f"{c:16s} {p:9.2f} {r:7.2f} {f1:6.2f} {row_sum:8d}")
    print(f"macro F1 = {np.mean(f1s):.4f}")

    print("\nTABLE III. FEVER confusion matrix (rows = true, columns = predicted)")
    print(f"{'':16s}" + "".join(f"{c[:12]:>14s}" for c in cols))
    for i, c in enumerate(FEVER_LABELS):
        print(f"{c:16s}" + "".join(f"{n:14d}" for n in cm[i]))
    print()

    # --- figures ---
    fig_isot(base, ver, args.out)
    fig_confusion(cm, cols, args.out)


if __name__ == "__main__":
    main()