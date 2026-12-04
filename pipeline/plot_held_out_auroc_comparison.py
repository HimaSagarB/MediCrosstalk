"""Plot held-out AUROC for the selected Layer 1 and Layer 2 models."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

ORGANS = [
    ("heart", "Hypertension\n(Heart)"),
    ("kidney", "Albuminuria\n(Kidney)"),
    ("liver", "Steatosis\n(Liver)"),
    ("pancreas", "Adenocarcinoma\n(Pancreas)"),
    ("adipose", "Obesity\n(Adipose)"),
]
STAGES = ("Layer 1 Final Isolated", "Layer 2 Final Cross-Organ")


def load_selected_metrics(organ):
    path = OUTPUTS / organ / "metrics_summary.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    selected = {row["Stage"]: row for row in rows if row["Stage"] in STAGES}
    missing = set(STAGES) - selected.keys()
    if missing:
        raise ValueError(f"Missing {sorted(missing)} from {path}")
    values = [float(selected[stage]["AUROC"]) for stage in STAGES]
    models = [selected[stage]["Model"].replace("Best: ", "") for stage in STAGES]
    return values, models


layer1, layer2, layer2_models = [], [], []
for organ, _ in ORGANS:
    values, models = load_selected_metrics(organ)
    layer1.append(values[0])
    layer2.append(values[1])
    layer2_models.append(models[1])

# The adipose summary CSV is rounded to three decimal places. The value supplied
# for the obesity result is 0.8131, so preserve that precision in this figure.
layer1[-1] = 0.8131

labels = [label for _, label in ORGANS]
x = np.arange(len(labels))
width = 0.34

fig, ax = plt.subplots(figsize=(11.5, 6.5), constrained_layout=True)
fig.patch.set_facecolor("#fbfcfe")
ax.set_facecolor("#fbfcfe")

bars_l1 = ax.bar(
    x - width / 2, layer1, width,
    label="Layer 1 — Random Forest",
    color="#3977b8", edgecolor="white", linewidth=0.8,
)
bars_l2 = ax.bar(
    x + width / 2, layer2, width,
    label="Layer 2 — selected model",
    color="#e8893a", edgecolor="white", linewidth=0.8,
)

ax.set_title("Held-Out AUROC by Organ Outcome", fontsize=17, weight="bold", pad=16)
ax.set_ylabel("AUROC", fontsize=12, weight="bold")
ax.set_xticks(x, labels, fontsize=10.5)
ax.set_ylim(0, 1.04)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.grid(axis="y", color="#d9e0e8", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#aab5c1")
ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=10)

for bars, values in ((bars_l1, layer1), (bars_l2, layer2)):
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=9, color="#263442",
        )

model_note = (
    "Selected Layer 2: Heart—Gated Bilinear Fusion; Kidney and Liver—"
    "Target-Centric Cross-Attention; Pancreas—Gated Bilinear Fusion; "
    "Adipose—Directed Bio-GNN."
)
fig.text(0.5, -0.015, model_note, ha="center", va="top", fontsize=8.5, color="#536273")

path = FIGURES / "held_out_auroc_comparison.png"
fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(path)
