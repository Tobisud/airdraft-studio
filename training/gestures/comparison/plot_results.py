"""Draw held-out comparison and learning curves for the AirDraft gesture benchmark."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


ORDER = ("snap", "clear", "expand", "exit_preview", "background")
DISPLAY = ("Snap", "Clear", "Expand", "Exit Preview", "No Action")
INK, MUTED = "#14253B", "#52647A"
MODELS = ("#245A97", "#186C64", "#A2552C")


def make_plots(report, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    models = report["models"]
    total = report["split"]["test"]["clips"]
    fig, (overall, matrix) = plt.subplots(1, 2, figsize=(11.4, 5.2),
                                         gridspec_kw={"width_ratios": (1.32, 1)})
    fig.subplots_adjust(left=.055, right=.96, bottom=.19, top=.74, wspace=.48)
    fig.text(.055, .946, "Hand gesture classifier comparison", fontsize=21, weight="bold", va="top")
    fig.text(.056, .87, f"Same {total} held-out clips across five classes · {report['evaluation_windows']} evaluation windows",
             fontsize=11.5, color=MUTED, va="top")
    overall.set_title("A   Overall performance", loc="left", fontsize=13, weight="bold", pad=11)
    overall.set(xlim=(0, 1), ylim=(2.64, -.61), xticks=np.linspace(0, 1, 6), yticks=[])
    overall.set_axisbelow(True)
    overall.grid(axis="x", color="#CBD7E3", linewidth=.6)
    overall.tick_params(axis="x", length=0, pad=6, colors=MUTED)
    overall.spines[["bottom", "left"]].set_visible(False)
    for row, (name, result) in enumerate(models.items()):
        windows = result["test_windows"]
        clean = sum(value["clean"] for value in result["test_replay"]["by_label"].values())
        overall.text(0, row-.47, name, weight="semibold", va="center")
        items = ((row-.24, windows["accuracy"], "#245A97", f"Window accuracy   {windows['accuracy']:.1%}"),
                 (row-.01, windows["macro_f1"], "#25647F", f"Window macro F1   {windows['macro_f1']:.4f}"),
                 (row+.22, clean / total, "#186C64", f"Clean clip replay   {clean}/{total}"))
        for y, value, color, text in items:
            overall.barh(y, 1, height=.20, color="#ECF1F6")
            overall.barh(y, value, height=.20, color=color)
            inside = value >= .56
            overall.text(.018 if inside else value+.018, y, text, color="white" if inside else INK,
                         va="center", fontsize=9, weight="semibold")

    matrix.set_title("B   Clean clips by gesture", loc="left", fontsize=13, weight="bold", pad=11)
    support = [report["split"]["test"]["by_label"][label] for label in ORDER]
    clean = np.array([[model["test_replay"]["by_label"][label]["clean"] for model in models.values()]
                      for label in ORDER])
    palette = LinearSegmentedColormap.from_list("clean_rates", ["#F2F5F8", "#D4E4EC", "#9FC9CB"])
    matrix.imshow(clean / np.array(support)[:, None], vmin=0, vmax=1, cmap=palette,
                  aspect="auto", interpolation="nearest")
    matrix.set(xticks=range(len(models)), xticklabels=("Snap-fine-tuned\nMLP", "Temporal CNN", "GRU"),
               yticks=range(len(ORDER)), yticklabels=DISPLAY)
    matrix.tick_params(axis="both", length=0, pad=8)
    for row, n in enumerate(support):
        for column, count in enumerate(clean[row]):
            matrix.text(column, row, f"{count}/{n}", ha="center", va="center",
                        weight="semibold" if count == n else "normal", color=INK, fontsize=12)
    matrix.spines[:].set_visible(False)
    matrix.set_xticks(np.arange(len(models) + 1) - .5, minor=True)
    matrix.set_yticks(np.arange(len(ORDER) + 1) - .5, minor=True)
    matrix.grid(which="minor", color="white", linewidth=1.4)
    matrix.tick_params(which="minor", length=0)
    fig.text(.056, .068, "A clean clip fires exactly one correct shortcut near the marked finish. No Action clips must stay quiet.",
             color=MUTED, fontsize=9)
    fig.savefig(out / "gesture-model-comparison.pdf")
    fig.savefig(out / "gesture-model-comparison.png", dpi=280)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    fig.suptitle("Snap fine-tuning and from-scratch training", weight="semibold")
    for (name, history), color in zip(report["training_history"].items(), MODELS):
        epochs = [row["epoch"] for row in history]
        for split, style in (("train", "-"), ("validation", "--")):
            axes[0].plot(epochs, [row[split]["loss"] for row in history], style, color=color,
                         label=f"{name} · {split}")
            axes[1].plot(epochs, [row[split]["accuracy"] for row in history], style, color=color)
        axes[2].plot(epochs, [row["validation_replay"]["macro_clean_rate"] for row in history],
                     color=color, label=name)
    for ax, title in zip(axes, ("Cross-entropy loss", "Window accuracy", "Validation replay by class")):
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=8, loc="lower right")
    axes[1].set(ylim=(0, 1.03))
    axes[2].set(ylim=(0, 1.03), ylabel="Mean clean rate")
    fig.savefig(out / "training-curves.png", dpi=200)
    plt.close(fig)
