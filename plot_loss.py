"""Draw the validation loss of every run in runs/ on one chart.

    pip install matplotlib
    python plot_loss.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {  # folder in runs/: (label, colour)
    "bigram": ("Bigram", "#257de0"),
    "1-layer-1-head": ("1 layer, 1 head", "#f47230"),
    "1-layer-4-heads": ("1 layer, 4 heads", "#00b894"),
    "gpt": ("4 layers, 4 heads", "#f2a600"),
    "gpt-gpu": ("6 layers, 6 heads", "#ee7fac"),
}
LABEL_SHIFT = {"gpt-gpu": 9, "1-layer-1-head": 2, "gpt": -5}  # stop overlaps
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for folder, (label, colour) in RUNS.items():
    path = Path("runs") / folder / "log.json"
    if not path.exists():
        continue
    history = json.loads(path.read_text())["history"][1:]  # skip the untrained model
    steps, losses = [h["step"] for h in history], [h["val"] for h in history]
    ax.plot(steps, losses, color=colour, linewidth=2, label=label)
    ax.annotate(f"{losses[-1]:.2f}", (steps[-1], losses[-1]), xytext=(6, LABEL_SHIFT.get(folder, 0)),
                textcoords="offset points", va="center", color=INK, fontsize=10)

ax.set_title("Validation loss while training", loc="left", color=INK, fontsize=13, weight="bold")
ax.set_xlabel("Training step", color=MUTED)
ax.set_ylabel("Cross-entropy (nats per character)", color=MUTED)
ax.tick_params(colors=MUTED, length=0)
ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
ax.spines[:].set_visible(False)
ax.set_ylim(top=3.0)
ax.legend(frameon=False, labelcolor=INK, loc="upper right", ncols=2)
fig.tight_layout()
Path("assets").mkdir(exist_ok=True)
fig.savefig("assets/loss_curve.png", dpi=160)
print("saved assets/loss_curve.png")
