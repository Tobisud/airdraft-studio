"""Fine-tune the deployed AirDraft MLP for Exit Preview and compare locked replays."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn

from compare_architectures import same_split, workspace_gate, preview_gate
from model import GestureMLP
from train import evaluate, plt, read_datasets, windows
from train_replay import completion_windows, fit, prepare_replays, replay, write_json


def splits_for_exit(prior_paths, new_path, reference, seed):
    train, validation, test = same_split(prior_paths, reference)
    previous_ids = {clip.id for group in (train, validation, test) for clip in group}
    combined = read_datasets([*prior_paths, new_path])
    new = [clip for clip in combined if clip.id not in previous_ids]
    if set(clip.label for clip in new) != {"exit_preview", "background"}:
        raise ValueError("The new export must contain Exit Preview and No Action clips.")
    by_label = {label: [clip for clip in new if clip.label == label] for label in ("exit_preview", "background")}
    rng = Random(seed)
    for label, test_count in (("exit_preview", 3), ("background", 2)):
        clips = by_label[label]
        validation_count = 2 if label == "exit_preview" else 1
        if len(clips) <= test_count + validation_count:
            raise ValueError(f"Insufficient new {label} clips for the split.")
        rng.shuffle(clips)
        test.extend(clips[:test_count])
        validation.extend(clips[test_count:test_count+validation_count])
        train.extend(clips[test_count+validation_count:])
    groups = [{clip.id for clip in group} for group in (train, validation, test)]
    if any(a & b for a, b in combinations(groups, 2)):
        raise ValueError("A clip appears in multiple splits.")
    return (train, validation, test), {clip.id for clip in new}


def score_model(model, recorded, labels, loss, window_data, new_ids):
    canvas = replay(model, recorded, labels, workspace_gate)
    exits = [clip for clip in recorded if clip.label == "exit_preview"]
    no_action = [clip for clip in recorded if clip.label == "background"]
    preview_idle = replay(model, no_action, labels, preview_gate)
    recent_exit = replay(model, [clip for clip in exits if clip.id in new_ids], labels, preview_gate)
    recent_idle = replay(model, [clip for clip in no_action if clip.id in new_ids], labels, preview_gate)
    return {
        "windows": evaluate(model, window_data, labels, loss),
        "replay": canvas,
        "preview_no_action": preview_idle["by_label"]["background"],
        "new_exit_preview": recent_exit["by_label"]["exit_preview"],
        "new_preview_no_action": recent_idle["by_label"]["background"],
    }


def plots(histories, reports, selected, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = dict(zip(histories, ("#345e9a", "#328564", "#a45530")))
    for name, history in histories.items():
        for split, style in (("train", "-"), ("validation", "--")):
            for ax, metric in zip(axes, ("loss", "accuracy")):
                ax.plot([row["epoch"] for row in history], [row[split][metric] for row in history],
                        style, color=colors[name], label=f"{name} · {split}")
    for ax, title in zip(axes, ("Cross-entropy loss", "Window classification accuracy")):
        ax.set(xlabel="Fine-tuning epoch", title=title)
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.savefig(out/"training-curves.png", dpi=150)
    plt.close(fig)

    names = ("Snap", "Clear", "Expand", "Exit Preview", "Preview no action")
    labels = ("snap", "clear", "expand", "exit_preview")
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")
    for shift, name, color in ((-.18,"Deployed MLP","#345e9a"),(.18,selected,"#328564")):
        result = reports[name]["test"]
        rows = [result["replay"]["by_label"][label] for label in labels] + [result["preview_no_action"]]
        bars = ax.bar(positions+shift, [r["clean"]/r["clips"] for r in rows], .34, label=name, color=color)
        ax.bar_label(bars, labels=[f"{r['clean']}/{r['clips']}" for r in rows], padding=3)
    ax.set(xticks=positions, xticklabels=names, ylabel="Share of clips handled correctly",
           title="Held-out replay before and after fine-tuning", ylim=(0,1.16))
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=.18)
    fig.savefig(out/"exit-replay-comparison.png", dpi=150)
    plt.close(fig)


def run(args):
    torch.set_num_threads(2)
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    labels = original["labels"]
    if ref["labels"] != labels:
        raise ValueError("The reference split and checkpoint disagree on gesture labels.")
    (training, validation, test), new_ids = splits_for_exit(args.prior, args.new, ref, args.seed)
    training_windows = completion_windows(training, labels)
    validation_windows, test_windows = windows(validation, labels), windows(test, labels)
    validation_replays = prepare_replays(validation)
    preview_validation = [clip for clip in validation_replays if clip.label == "background"]
    loss = nn.CrossEntropyLoss()

    def initialize(model, freeze):
        model.load_state_dict(original["state_dict"])
        if freeze:
            for layer in list(model.children())[:-1]:
                layer.requires_grad_(False)

    def checkpoint_key(model, events, window_key):
        preview_idle = replay(model, preview_validation, labels, preview_gate)["by_label"]["background"]
        exit_result = events["by_label"]["exit_preview"]
        return (preview_idle["clean"], exit_result["clean"], -exit_result["clips_with_false_trigger"],
                events["macro_clean_rate"], -events["clips_with_false_trigger"], *window_key)

    choices, histories = {}, {}
    recent_training = [clip for clip in training if clip.id in new_ids]
    for name, freeze, rate, inputs in (
        ("Head-only fine-tune", True, .0005, training_windows),
        ("Full-network fine-tune", False, .0002, training_windows),
        ("New-session weighted fine-tune", False, .0006,
         completion_windows(training + recent_training * 2, labels)),
    ):
        print(f"Training {name}: {len(training)} clips", flush=True)
        candidates, history = fit(
            inputs, validation_windows, validation_replays, labels, args.epochs, args.seed,
            initialize=lambda model: initialize(model, freeze), learning_rate=rate, eligibility=workspace_gate,
            select=checkpoint_key,
        )
        choices[name] = candidates["replay"]
        histories[name] = history

    selected = max(choices, key=lambda name: choices[name]["key"])
    test_replays = prepare_replays(test)
    options = {"Deployed MLP": {"state":original["state_dict"], "epoch":None}, **choices}
    reports = {}
    for name, candidate in options.items():
        model = GestureMLP(len(labels))
        model.load_state_dict(candidate["state"])
        model.eval()
        reports[name] = {
            "epoch": candidate["epoch"],
            "validation": score_model(model, validation_replays, labels, loss, validation_windows, new_ids),
            "test": score_model(model, test_replays, labels, loss, test_windows, new_ids),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    best_model = GestureMLP(len(labels))
    best_model.load_state_dict(choices[selected]["state"])
    best_model.eval()
    (args.out/"gesture-model.json").write_text(
        json.dumps(best_model.browser_model(labels), separators=(",", ":"))+"\n", encoding="utf-8"
    )
    torch.save({"state_dict":best_model.state_dict(), "labels":labels, "fine_tuning":selected},
               args.out/"gesture-model.pt")
    write_json(args.out/"metrics.json", {
        "selected_by_validation":selected, "labels":labels, "seed":args.seed, "epochs":args.epochs,
        "new_sample_ids":sorted(new_ids),
        "splits": {
            name:{"sample_ids":[clip.id for clip in group], "by_label":dict(Counter(clip.label for clip in group)),
                  "new_by_label":dict(Counter(clip.label for clip in group if clip.id in new_ids))}
            for name,group in (("train",training),("validation",validation),("test",test))
        },
        "reports":reports, "history":histories,
    })
    plots(histories, reports, selected, args.out)
    for name, result in reports.items():
        for split in ("validation","test"):
            details = result[split]
            print(name, "epoch", result["epoch"], split,
                  [(label,row["clean"],row["clips"],row["clips_with_false_trigger"])
                   for label,row in details["replay"]["by_label"].items()],
                  "new exit", details["new_exit_preview"],
                  "preview no action", details["preview_no_action"], flush=True)
    print("Selected by validation:",selected, flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, nargs="+", required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    run(args)
