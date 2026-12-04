"""Compare the deployed gesture MLP, a compact temporal CNN, and a GRU."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model import GestureMLP, count_parameters, trigger_threshold
from temporal_models import GestureGRU, TemporalCNN
from train import evaluate, plt, read_datasets, windows
from train_replay import completion_windows, fit, prepare_replays, replay, write_json


def same_split(paths, reference):
    by_id = {clip.id: clip for clip in read_datasets(paths)}
    groups = [
        reference["splits"][name]["sample_ids"]
        for name in ("train", "validation", "test")
    ]
    ids = [set(group) for group in groups]
    if any(len(group) != len(keys) for group, keys in zip(groups, ids)):
        raise ValueError("The reference split contains duplicate clip IDs.")
    if set.union(*ids) != set(by_id) or any(a & b for a, b in combinations(ids, 2)):
        raise ValueError("The supplied clips do not match the reference split.")
    return tuple([by_id[key] for key in group] for group in groups)


def released(clip, prediction_index):
    # These two wrist-relative fingertip positions have already been divided by palm scale.
    frame = clip.features[prediction_index, -1]
    return torch.linalg.vector_norm(frame[12:14] - frame[24:26]).item() >= .25


def workspace_gate(clip, label, index):
    if clip.label == "exit_preview":
        return preview_gate(clip, label, index)
    return label != "exit_preview" and (label == "clear" or released(clip, index))


def preview_gate(clip, label, index):
    return label == "exit_preview" and released(clip, index)


def make_plots(histories, report, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = {"MLP": "#486893", "Temporal CNN": "#ad5532", "GRU": "#348164"}
    for name, history in histories.items():
        for split, line in (("train", "-"), ("validation", "--")):
            for ax, metric in zip(axes, ("loss", "accuracy")):
                ax.plot([row["epoch"] for row in history],
                        [row[split][metric] for row in history],
                        line, color=colors[name], label=f"{name} · {split}")
    for ax, title in zip(axes, ("Cross-entropy loss", "Window classification accuracy")):
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)

    order = ["snap", "clear", "expand", "exit_preview", "background"]
    position = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for shift, (name, result) in zip((-.26,0,.26), report.items()):
        rows = [result["test_replay"]["by_label"][label] for label in order]
        bars = ax.bar(position + shift, [row["clean"] / row["clips"] for row in rows],
                      width=.23, color=colors[name], label=name)
        ax.bar_label(bars, labels=[f"{row['clean']}/{row['clips']}" for row in rows], padding=3, fontsize=9)
    ax.set(xticks=position, xticklabels=("Snap", "Clear", "Expand", "Exit Preview", "No Action"),
           ylabel="Share of clips handled correctly", title="Held-out gesture replay", ylim=(0,1.15))
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="upper left", ncols=3)
    fig.savefig(out / "replay-comparison.png", dpi=160)
    plt.close(fig)


def run(args):
    torch.set_num_threads(2)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    if reference["labels"] != labels:
        raise ValueError("The reference results use a different class list.")
    train, validation, test = same_split(args.datasets, reference)
    training_data = completion_windows(train, labels)
    validation_data, test_data = windows(validation, labels), windows(test, labels)
    validation_replays, test_replays = prepare_replays(validation), prepare_replays(test)
    test_background = [clip for clip in test_replays if clip.label == "background"]

    selected = reference["selected_by_validation_replay"]
    mlp = GestureMLP(len(labels))
    mlp.load_state_dict(checkpoint["state_dict"])
    models = {"MLP": (mlp, reference["candidates"][selected]["epoch"])}
    histories = {"MLP": reference["history"][selected]}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, factory, filename in (
        ("Temporal CNN", TemporalCNN, "temporal-cnn.pt"), ("GRU", GestureGRU, "gesture-gru.pt")
    ):
        print(f"Training {name} on {len(train)} clips", flush=True)
        choices, history = fit(training_data, validation_data, validation_replays, labels,
                               args.epochs, args.seed, eligibility=workspace_gate, model_factory=factory)
        chosen = choices["replay"]
        model = factory(len(labels))
        model.load_state_dict(chosen["state"])
        model.eval()
        torch.save({"model_type": name, "state_dict": model.state_dict(), "labels": labels,
                    "epoch": chosen["epoch"]}, args.out / filename)
        models[name] = model, chosen["epoch"]
        histories[name] = history

    reports = {}
    for name, (model, epoch) in models.items():
        model.eval()
        validation_comparison = replay(model, validation_replays, labels, workspace_gate)
        test_comparison = replay(model, test_replays, labels, workspace_gate)
        window = evaluate(model, test_data, labels, nn.CrossEntropyLoss())
        reports[name] = {
            "parameters": count_parameters(model), "checkpoint_epoch": epoch, "test_windows": window,
            "validation_replay": {key: value for key, value in validation_comparison.items() if key != "details"},
            "test_replay": test_comparison,
            "test_preview_no_action": replay(model, test_background, labels, preview_gate)["by_label"]["background"],
        }
        rows = test_comparison["by_label"]
        print(name, reports[name]["parameters"], "epoch", epoch,
              "window accuracy", round(window["accuracy"],3), "F1", round(window["macro_f1"],3),
              "clean", [(k,v["clean"],v["clips"]) for k,v in rows.items()],
              "false-trigger clips", test_comparison["clips_with_false_trigger"], flush=True)

    write_json(args.out / "metrics.json", {
        "labels": labels, "splits": reference["splits"], "new_training_epochs": args.epochs, "seed": args.seed,
        "thresholds": {label:trigger_threshold(label) for label in labels if label != "background"},
        "reports": reports, "training_history": histories,
    })
    make_plots(histories, reports, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    run(args)
