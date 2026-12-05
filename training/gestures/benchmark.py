"""Train and evaluate three models on the same AirDraft gesture clips."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from torch import nn

from compare_architectures import preview_gate, same_split, workspace_gate
from model import FRAME_COUNT, WINDOW_MS, GestureMLP, count_parameters, trigger_threshold
from temporal_models import GestureGRU, TemporalCNN
from train import evaluate, resolve_dataset_paths, windows
from train_replay import completion_windows, fit, prepare_replays, replay, write_json

from .plot_results import make_plots


ARCHITECTURES = (
    ("MLP", GestureMLP, "mlp.pt"),
    ("Temporal CNN", TemporalCNN, "temporal-cnn.pt"),
    ("GRU", GestureGRU, "gru.pt"),
)
PREVIEW_EXIT_THRESHOLD = .72
LEARNING_RATE = .001


def exit_threshold(clip):
    return PREVIEW_EXIT_THRESHOLD


def write_clip_report(out, replays, reports):
    with (out / "test-clip-results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("clip_id", "actual", "model", "clean", "outcome", "events"))
        for clip in replays:
            for name, result in reports.items():
                events = result["test_replay"]["details"][clip.id]["events"]
                if clip.label == "background":
                    outcome = "clean" if not events else "false_trigger"
                elif not events:
                    outcome = "missed"
                elif len(events) == 1 and events[0]["result"] == "on_time":
                    outcome = "clean"
                else:
                    outcome = "false_trigger"
                writer.writerow((clip.id, clip.label, name, int(outcome == "clean"),
                                 outcome, json.dumps(events, separators=(",", ":"))))


def benchmark(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose an empty comparison output folder.")
    torch.set_num_threads(2)
    reference = json.loads(args.split.read_text(encoding="utf-8"))
    labels = reference["labels"]
    splits = same_split(resolve_dataset_paths(args.datasets), reference)
    for group in splits:
        if {clip.label for clip in group} != set(labels):
            raise ValueError("Every split must include all five gesture classes.")

    train, validation, test = splits
    train_data = completion_windows(train, labels)
    validation_data = windows(validation, labels)
    test_data = windows(test, labels)
    validation_replays = prepare_replays(validation)
    test_replays = prepare_replays(test)
    test_background = [clip for clip in test_replays if clip.label == "background"]
    reports, histories = {}, {}
    args.out.mkdir(parents=True, exist_ok=True)

    for name, architecture, filename in ARCHITECTURES:
        print(f"Training {name} on {len(train)} clips", flush=True)
        choices, history = fit(
            train_data, validation_data, validation_replays, labels, args.epochs, args.seed,
            learning_rate=LEARNING_RATE, eligibility=workspace_gate, model_factory=architecture,
            exit_threshold=exit_threshold,
        )
        choice = choices["replay"]
        model = architecture(len(labels))
        model.load_state_dict(choice["state"])
        model.eval()
        test_windows = evaluate(model, test_data, labels, nn.CrossEntropyLoss())
        test_replay = replay(model, test_replays, labels, workspace_gate, exit_threshold)
        preview_background = replay(model, test_background, labels, preview_gate, exit_threshold)
        reports[name] = {
            "checkpoint": filename,
            "checkpoint_epoch": choice["epoch"],
            "parameters": count_parameters(model),
            "test_windows": test_windows,
            "test_replay": test_replay,
            "test_preview_no_action": preview_background["by_label"]["background"],
        }
        histories[name] = history
        torch.save({"model_type": name, "state_dict": model.state_dict(), "labels": labels,
                    "epoch": choice["epoch"]}, args.out / filename)
        clean = sum(row["clean"] for row in test_replay["by_label"].values())
        print(f"{name} · epoch {choice['epoch']} · window accuracy {test_windows['accuracy']:.1%}"
              f" · macro F1 {test_windows['macro_f1']:.4f} · clean replay {clean}/{len(test)}", flush=True)

    report = {
        "labels": labels,
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": LEARNING_RATE,
        "window_ms": WINDOW_MS,
        "frames_per_window": FRAME_COUNT,
        "evaluation_windows": len(test_data[1]),
        "thresholds": {label: PREVIEW_EXIT_THRESHOLD if label == "exit_preview" else trigger_threshold(label)
                       for label in labels if label != "background"},
        "split": {role: {"clips": len(group), "by_label": dict(Counter(clip.label for clip in group))}
                  for role, group in zip(("train", "validation", "test"), splits)},
        "models": reports,
        "training_history": histories,
    }
    write_json(args.out / "metrics.json", report)
    write_json(args.out / "split.json", reference)
    write_clip_report(args.out, test_replays, reports)
    make_plots(report, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="Gesture JSON files or folders containing them.")
    parser.add_argument("--split", type=Path, default=Path("comparison/split.json"))
    parser.add_argument("--out", type=Path, default=Path("comparison-rerun"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    benchmark(args)
