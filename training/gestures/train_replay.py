"""Compare window and replay checkpoint selection for an AirDraft gesture model."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MAX_GAP_MS, GestureMLP, gesture_features, mirror, trigger_threshold
from train import evaluate, grouped_split, plt, read_datasets, resolve_dataset_paths, windows


@dataclass
class ReplayClip:
    id: str
    label: str
    finish: float | None
    times: list
    resets: list
    features: torch.Tensor


def prepare_replays(clips):
    results = []
    for clip in clips:
        previous_frame = -np.inf
        previous_prediction = -np.inf
        reset = True
        times, resets, data = [], [], []
        for time in clip.times:
            if time - previous_frame > MAX_GAP_MS:
                previous_prediction = -np.inf
                reset = True
            previous_frame = time
            if time - previous_prediction < 40:
                continue
            features = gesture_features(clip.times, clip.points, time)
            if features is None:
                continue
            times.append(float(time))
            resets.append(reset)
            data.append(features)
            previous_prediction = time
            reset = False
        if not data:
            raise ValueError(f"Clip {clip.id} has no tracked replay windows.")
        results.append(ReplayClip(clip.id, clip.label, clip.end_ms, times, resets, torch.from_numpy(np.stack(data))))
    return results


@torch.no_grad()
def replay(model, replays, labels, eligibility=None, exit_threshold=None):
    model.eval()
    summary = {label: {"clips": 0, "correct": 0, "clean": 0, "clips_with_false_trigger": 0} for label in labels}
    details = {}
    for clip in replays:
        scores, winners = model(clip.features).softmax(1).max(1)
        events = []
        matched = False
        for index, (time, reset, score, winner) in enumerate(
            zip(clip.times, clip.resets, scores.tolist(), winners.tolist())
        ):
            if reset:
                candidate, latched, neutral, last_action = None, False, 0, -np.inf
            label = labels[winner]
            threshold = trigger_threshold(label)
            if exit_threshold is not None and label == "exit_preview":
                threshold = exit_threshold(clip)
            if label == "background" or score < threshold:
                candidate = None
                neutral += 1
                if neutral >= 3:
                    latched = False
                continue
            neutral = 0
            if latched or time - last_action < 1000 or (eligibility and not eligibility(clip, label, index)):
                candidate = None
                continue
            if candidate != label:
                candidate = label
                continue
            candidate, latched, last_action = None, True, time
            offset = time - clip.finish if clip.finish is not None else None
            if clip.label == "background":
                reason = "false_action_on_background"
            elif label != clip.label:
                reason = "wrong_command"
            elif offset < -120:
                reason = "early"
            elif offset > 250:
                reason = "late"
            elif matched:
                reason = "duplicate"
            else:
                reason = "on_time"
                matched = True
            events.append({"label": label, "time_ms": time, "offset_ms": offset, "score": score, "result": reason})
        row = summary[clip.label]
        false = any(event["result"] != "on_time" for event in events)
        correct = matched or (clip.label == "background" and not false)
        row["clips"] += 1
        row["correct"] += int(correct)
        row["clean"] += int(correct and not false)
        row["clips_with_false_trigger"] += int(false)
        details[clip.id] = {"label": clip.label, "finish_ms": clip.finish, "events": events}
    return {
        "by_label": summary,
        "macro_clean_rate": float(np.mean([row["clean"] / row["clips"] for row in summary.values() if row["clips"]])),
        "clips_with_false_trigger": sum(row["clips_with_false_trigger"] for row in summary.values()),
        "details": details,
    }


def completion_windows(clips, labels):
    """Train on finish windows and explicitly label some lead-ins as no action."""
    clips_without_commands = [clip for clip in clips if clip.end_ms is None]
    x, y = windows(clips_without_commands, labels, augment=True)
    features, targets = list(x.numpy()), y.tolist()
    for clip in clips:
        if clip.end_ms is None:
            continue
        for deltas, label in (
            ((-40, 0, 40, 80, 120, 160), clip.label),
            ((-600, -450, -300, -200), "background"),
        ):
            for offset in deltas:
                row = gesture_features(clip.times, clip.points, clip.end_ms + offset)
                if row is not None:
                    features.extend((row, mirror(row)))
                    targets.extend([labels.index(label)] * 2)
    return torch.from_numpy(np.stack(features)), torch.tensor(targets, dtype=torch.long)


def fit(train_data, validation_data, validation_replays, labels, epochs, seed,
        initialize=None, learning_rate=.001, eligibility=None, model_factory=GestureMLP, select=None, exit_threshold=None):
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(*train_data), batch_size=32, shuffle=True)
    model = model_factory(len(labels))
    if initialize:
        initialize(model)
    counts = torch.bincount(train_data[1], minlength=len(labels)).float()
    training_loss = nn.CrossEntropyLoss(weight=counts.sum() / (len(labels) * counts))
    evaluation_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    best = {}
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = training_loss(model(x), y)
            loss.backward()
            optimizer.step()
        training = evaluate(model, train_data, labels, evaluation_loss)
        validation = evaluate(model, validation_data, labels, evaluation_loss)
        events = replay(model, validation_replays, labels, eligibility, exit_threshold)
        history.append({
            "epoch": epoch, "train": training, "validation": validation,
            "validation_replay": {k: v for k, v in events.items() if k != "details"},
        })
        window_key = (validation["macro_f1"], -validation["loss"])
        replay_key = select(model, events, window_key) if select else (events["macro_clean_rate"], -events["clips_with_false_trigger"], *window_key)
        for name, metric in (("window", window_key), ("replay", replay_key)):
            if name not in best or metric > best[name]["key"]:
                best[name] = {
                    "key": metric, "epoch": epoch,
                    "state": {key: value.clone() for key, value in model.state_dict().items()},
                    "validation_replay": events,
                }
    return best, history


def write_curves(histories, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    colors = dict(zip(histories, ("#345e9a", "#a04a2c", "#357a65")))
    for name, history in histories.items():
        epoch = [row["epoch"] for row in history]
        for key, style in (("train", "-"), ("validation", "--")):
            axes[0].plot(epoch, [row[key]["loss"] for row in history], style, color=colors[name], label=f"{name} · {key}")
            axes[1].plot(epoch, [row[key]["accuracy"] for row in history], style, color=colors[name])
        axes[2].plot(epoch, [row["validation_replay"]["macro_clean_rate"] for row in history], color=colors[name], label=name)
    for axis, title in zip(axes, ("Cross-entropy loss", "Window accuracy", "Validation replay · class mean")):
        axis.set(xlabel="Epoch", title=title)
        axis.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    axes[1].set(ylim=(0, 1.04))
    axes[2].set(ylim=(0, 1.04))
    axes[2].legend(fontsize=8)
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run(args):
    torch.set_num_threads(2)
    clips = read_datasets(resolve_dataset_paths(args.datasets))
    labels = ["background", *sorted({clip.label for clip in clips} - {"background"})]
    split_by = args.group_by
    train_clips, validation_clips, test_clips = grouped_split(clips, labels, split_by, args.seed)
    validation_data = windows(validation_clips, labels)
    test_data = windows(test_clips, labels)
    validation_replays = prepare_replays(validation_clips)
    test_replays = prepare_replays(test_clips)

    original, original_history = fit(windows(train_clips, labels, augment=True), validation_data,
                                     validation_replays, labels, args.epochs, args.seed)
    finish, finish_history = fit(completion_windows(train_clips, labels), validation_data,
                                 validation_replays, labels, args.epochs, args.seed)
    candidates = {
        "baseline": original["window"],
        "replay_selection": original["replay"],
        "finish_aware": finish["replay"],
    }
    selected = max(("replay_selection", "finish_aware"), key=lambda name: candidates[name]["key"])
    args.out.mkdir(parents=True, exist_ok=True)
    model = GestureMLP(len(labels))
    results = {}
    for name, checkpoint in candidates.items():
        model.load_state_dict(checkpoint["state"])
        model.eval()
        results[name] = {
            "checkpoint_epoch": checkpoint["epoch"],
            "validation_replay": checkpoint["validation_replay"],
            "test_windows": evaluate(model, test_data, labels, nn.CrossEntropyLoss()),
            "test_replay": replay(model, test_replays, labels),
        }
        if name in ("baseline", selected):
            suffix = "" if name == selected else "-baseline"
            (args.out / f"gesture-model{suffix}.json").write_text(
                json.dumps(model.browser_model(labels), separators=(",", ":")) + "\n", encoding="utf-8"
            )
        if name == selected:
            torch.save({"state_dict": model.state_dict(), "labels": labels}, args.out / "gesture-model.pt")
    histories = {"Original windows": original_history, "Finish-aware windows": finish_history}
    finish_audit = {
        clip.id: {"clip": index, "label": clip.label, "finish_ms": clip.end_ms,
                  "after_finish_ms": float(clip.times[-1] - clip.end_ms)}
        for index, clip in enumerate(clips, start=1) if clip.end_ms is not None
    }
    write_json(args.out / "metrics.json", {
        "labels": labels, "seed": args.seed, "split_by": split_by, "selected_by_validation_replay": selected,
        "splits": {
            name: {"clips": len(group), "percent": 100 * len(group) / len(clips),
                   "by_label": dict(Counter(clip.label for clip in group)),
                   "sample_ids": [clip.id for clip in group]}
            for name, group in zip(("train", "validation", "test"), (train_clips, validation_clips, test_clips))
        },
        "thresholds": {label: trigger_threshold(label) for label in labels if label != "background"},
        "finish_audit": finish_audit, "results": results, "history": histories,
    })
    write_curves(histories, args.out)
    for name, model_result in results.items():
        valid = model_result["validation_replay"]
        test = model_result["test_replay"]
        print(name, model_result["checkpoint_epoch"], f"validation macro replay {valid['macro_clean_rate']:.3f}",
              [(label, val["clean"], val["clips"], val["clips_with_false_trigger"]) for label, val in test["by_label"].items()])
    print("Selected on validation:", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("gesture-results"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-by", choices=("participant", "session", "id"), default="participant")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least one")
    try:
        run(args)
    except ValueError as error:
        parser.exit(2, f"Training data error: {error}\n")
