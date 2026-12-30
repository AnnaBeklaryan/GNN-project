"""Step 6: draw the two report figures from the result files (no training here).

Usage: python3 plot_figures.py RESULTS FIGURES
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, INK, GRID = "#257de0", "#e0702a", "#191919", "#dddddd"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig)


def clean(ax, labels):
    ax.set_yticks(range(len(labels)), labels); ax.invert_yaxis()
    ax.tick_params(length=0); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)


# Figure 1: AUC with one feature group only, and with that group removed
fe = pd.read_csv(f"{R}/feature_experiments.csv").set_index(["model", "features"]).AUC
groups = {"degree": "Degree", "neighbourhood": "Neighbourhood", "global": "Global", "embedding": "Embedding",
          "text_pair": "Text pair", "text_node": "Text node", "text_graph": "Text-graph"}
only = lambda m: [fe[m, f"only {g}"] for g in groups] + [fe[m, "all graph groups"], fe[m, "all text groups"], fe[m, "all"]]
labels = list(groups.values()) + ["All graph groups", "All text groups", "All seven groups"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.95), width_ratios=[1.45, 1], layout="constrained")
for m, c, off in (("LightGBM", BLUE, -0.2), ("Logistic regression", ORANGE, 0.2)):
    y, x = np.arange(len(labels)) + off, only(m)
    a.barh(y, np.array(x) - 0.5, left=0.5, height=0.36, color=c, label=m)
    for i, v in zip(y, x):
        a.text(max(v, 0.5) + 0.005, i, f"{v:.3f}", va="center", fontsize=6.3)
clean(a, labels); a.set_xlim(0.49, 0.95); a.set_xlabel("AUC (bars start at 0.5 = guessing)")
a.axvline(0.5, color="#666666", lw=0.9); a.axhline(6.5, color="#999999", lw=0.6)
a.set_title("Only these features", fontsize=9)
for m, c, off in (("LightGBM", BLUE, -0.2), ("Logistic regression", ORANGE, 0.2)):
    d = [fe[m, f"without {g}"] - fe[m, "all"] for g in groups]
    b.barh(np.arange(len(groups)) + off, d, height=0.36, color=c)
    for i, v in enumerate(d):
        b.text(v + (0.00015 if v >= 0 else -0.00015), i + off, f"{v:+.3f}".replace("-", "\u2212").replace("+0.000", "0.000").replace("\u22120.000", "0.000"),
               va="center", ha="left" if v >= 0 else "right", fontsize=6.3)
clean(b, list(groups.values())); b.axvline(0, color="#666666", lw=0.9); b.set_xlim(-0.0092, 0.0032)
b.set_xticks([-0.005, 0]); b.set_xlabel("Change in AUC"); b.set_title("Without this group", fontsize=9)
fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, fontsize=8.5)
save(fig, "feature_groups")

# Figure 2: accuracy of every model on each of the 8 final splits, with the AUC values beside it
mc = pd.read_csv(f"{R}/model_comparison.csv").set_index("model")
ex = pd.concat([pd.read_csv(f"{R}/{f}.csv") for f in ("extra_experiments", "transductive")]).set_index("model")
tr = pd.read_csv(f"{R}/train_auc.csv").set_index("model").train_AUC
s = pd.concat([pd.read_csv(f"{R}/{f}.csv") for f in ("split_scores", "split_scores_extra", "split_scores_transductive")])
s = s[s.split >= 9]                                    # the final splits only
models = {"Logistic regression": "Logistic regression", "SVM (RBF)": "SVM (RBF)", "Random forest": "Random forest",
          "LightGBM": "LightGBM", "GNN": "GNN (GraphSAGE)", "GraphSAGE + pair features": "GraphSAGE + pair features",
          "Ensemble": "Ensemble (first)", "final (average of passes 3-5)": "Final method (submitted)"}
COLX = [1.12, 1.31, 1.49, 1.67]                        # x positions of the four number columns
fig, a = plt.subplots(figsize=(6.5, 2.25))
fig.subplots_adjust(left=0.29, right=0.675, top=0.83, bottom=0.2)
for i, m in enumerate(models):
    v = s[s.model == m].accuracy.to_numpy()
    a.scatter(v, np.full(len(v), i), s=20, color=BLUE, alpha=0.45, lw=0, label="One split" if i == 0 else None)
    a.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2, label="Mean of 8 splits" if i == 0 else None)
    q = (mc if m in mc.index else ex).loc[m]
    cells = [f"{v.mean():.3f}", f"{tr[m]:.3f}" if m in tr else "\u2013", f"{q.tune_AUC:.3f}", f"{q.report_AUC:.3f}"]
    for x, c in zip(COLX, cells):
        a.text(x, i, c, va="center", ha="center", fontsize=8, transform=a.get_yaxis_transform())
clean(a, list(models.values())); a.set_xlabel("Accuracy");
for x, c in zip(COLX, ["Mean\naccuracy", "Train\nAUC", "Tuning\nAUC", "Final\nAUC"]):
    a.text(x, -0.75, c, ha="center", va="bottom", fontsize=8, transform=a.get_yaxis_transform())
a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8, columnspacing=1.2, handletextpad=0.4)
a.set_xticks([0.76, 0.78, 0.80, 0.82, 0.84])
save(fig, "model_comparison")
