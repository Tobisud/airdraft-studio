"""Train the AirDraft gesture classifier from exported landmark clips."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from glob import glob
from itertools import combinations
import json
from os.path import exists
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import CLASSES_REQUIRED, MAX_GAP_MS, WINDOW_MS, GestureMLP, count_parameters, gesture_features, mirror, trigger_threshold


@dataclass
class Clip:
    id: str
    participant: str
    session: str
    label: str
    end_ms: float | None
    times: np.ndarray
    points: np.ndarray


def resolve_dataset_paths(inputs):
    """Accept explicit files, folders, and patterns passed literally by the shell."""
    paths = []
    for value in inputs:
        matches = [value] if exists(value) else sorted(glob(value))
        files = []
        for match in map(Path, matches):
            if match.is_dir():
                files.extend(path for path in sorted(match.glob("*.json")) if path.is_file())
            elif match.is_file():
                files.append(match)
        if not files:
            raise ValueError(f"no dataset files found for {value!r}; check the path or pass a folder containing gesture JSON exports")
        paths.extend(files)
    return list(dict.fromkeys(paths))


def read_datasets(paths):
    clips = []
    seen = {}
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["format"] != "airdraft-gestures-v1":
                raise ValueError("expected an AirDraft gesture dataset")
            participant, session = data["participant"], data["session"]
            if not isinstance(participant, str) or not participant.strip() or not isinstance(session, str) or not session:
                raise ValueError("a participant code and session ID are required")
            for sample in data["samples"]:
                sample_id = sample["id"]
                signature = (participant, session, sample)
                if sample_id in seen:
                    if seen[sample_id] != signature:
                        raise ValueError(f"conflicting copies of sample {sample_id}")
                    continue
                seen[sample_id] = signature
                label, end = sample["label"], sample["endMs"]
                times = np.array([frame["t"] for frame in sample["frames"]], dtype=np.float64)
                points = np.array([frame["points"] for frame in sample["frames"]], dtype=np.float64)
                if not isinstance(sample_id, str) or not sample_id or not isinstance(label, str) or not label:
                    raise ValueError("sample IDs and labels must be nonempty strings")
                if not (len(times) >= 2 and points.shape == (len(times), 63)
                        and np.isfinite(points).all() and np.isfinite(times).all()
                        and np.all(np.diff(times) > 0)):
                    raise ValueError(f"invalid or incomplete landmarks in sample {sample_id}")
                points = points.reshape(-1, 21, 3)
                if label == "background":
                    if end is not None or not any(
                        gesture_features(times, points, t) is not None for t in times
                    ):
                        raise ValueError(f"no usable window in no-action sample {sample_id}")
                elif not isinstance(end, (float, int)) or not np.isfinite(end) or gesture_features(times, points, end) is None:
                    raise ValueError(f"sample {sample_id} needs a tracked gesture finish")
                clips.append(Clip(sample_id, participant.strip(), session, label, end, times, points))
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    missing = CLASSES_REQUIRED - {clip.label for clip in clips}
    if missing:
        raise ValueError(f"record samples for {', '.join(sorted(missing))}")
    return clips


def grouped_split(clips, labels, group_by, seed):
    """Aim for 70/15/15 by clip count with whole participants or sessions held out."""
    groups = defaultdict(list)
    for clip in clips:
        groups[getattr(clip, group_by)].append(clip)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError(f"need at least three {group_by} groups with examples of every class")
    counts = {key: Counter(clip.label for clip in group) for key, group in groups.items()}
    total = Counter(clip.label for clip in clips)
    for label in labels:
        if sum(count[label] > 0 for count in counts.values()) < 3:
            raise ValueError(f"{label} needs recordings from at least three {group_by} groups")
    ratios = (.70, .15, .15)
    rng = random.Random(seed)
    held_out_count = max(1, round(.15 * len(keys)))
    best = None
    # Enumerate tiny datasets, then search seeded grouped splits for larger ones.
    if len(keys) <= 10:
        plans = (
            (set(keys) - set(val) - set(test), val, test)
            for val in combinations(keys, held_out_count)
            for test in combinations([key for key in keys if key not in val], held_out_count)
        )
    else:
        def sample_plans():
            for _ in range(2000):
                order = rng.sample(keys, len(keys))
                yield (order[2 * held_out_count:], order[:held_out_count], order[held_out_count:2 * held_out_count])
        plans = sample_plans()
    for plan in plans:
        split_counts = [sum((counts[key] for key in group), Counter()) for group in plan]
        if any(not count[label] for count in split_counts for label in labels):
            continue
        score = sum(
            abs(count[label] / total[label] - ratio)
            for count, ratio in zip(split_counts, ratios) for label in labels
        )
        if best is None or score < best[0]:
            best = (score, [sorted(group) for group in plan])
    if best is None:
        raise ValueError("could not hold out every class; record each label together in more groups")
    return tuple([clip for key in group for clip in groups[key]] for group in best[1])


def windows(clips, labels, augment=False):
    batch, targets = [], []
    for clip in clips:
        if clip.end_ms is None:
            ends = clip.times[clip.times >= clip.times[0] + WINDOW_MS]
            valid = [data for end in ends if (data := gesture_features(clip.times, clip.points, end)) is not None]
            chosen = np.unique(np.linspace(0, len(valid) - 1, min(7, len(valid)), dtype=int))
            examples = [valid[i] for i in chosen]
        else:
            offsets = (-80, -40, 0, 40, 80) if augment else (0,)
            examples = [
                data for offset in offsets
                if (data := gesture_features(clip.times, clip.points, clip.end_ms + offset)) is not None
            ]
        if augment:
            examples += [mirror(data) for data in examples]
        batch.extend(examples)
        targets.extend([labels.index(clip.label)] * len(examples))
    return torch.from_numpy(np.stack(batch)), torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def evaluate(model, dataset, labels, loss_fn):
    model.eval()
    x, y = dataset
    logits = model(x)
    predicted = logits.argmax(1)
    matrix = torch.bincount(y * len(labels) + predicted, minlength=len(labels) ** 2)
    matrix = matrix.reshape(len(labels), len(labels)).numpy()
    per_class = {}
    for i, label in enumerate(labels):
        true_positive = int(matrix[i, i])
        actual, predicted_count = int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = true_positive / max(predicted_count, 1)
        recall = true_positive / max(actual, 1)
        per_class[label] = {
            "precision": precision, "recall": recall, "support": actual,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        }
    return {
        "loss": loss_fn(logits, y).item(),
        "accuracy": (predicted == y).float().mean().item(),
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "confusion_matrix": matrix.tolist(), "per_class": per_class,
    }


@torch.no_grad()
def evaluate_triggers(model, clips, labels):
    """Replay held-out sequences with the browser's confidence and timing gates."""
    result = {label: {"clips": 0, "correct": 0, "clips_with_false_trigger": 0} for label in labels}
    for clip in clips:
        result[clip.label]["clips"] += 1
        data, times = [], []
        predicted_at = -np.inf
        for time in clip.times:
            if time - predicted_at < 40:
                continue
            feature = gesture_features(clip.times, clip.points, time)
            if feature is not None:
                data.append(feature)
                times.append(time)
                predicted_at = time
        scores, winners = model(torch.from_numpy(np.stack(data))).softmax(1).max(1)
        candidate = None
        latched = False
        neutral_frames = 0
        last_action = -np.inf
        previous = -np.inf
        matched = False
        false_trigger = False
        for time, score, winner in zip(times, scores.tolist(), winners.tolist()):
            if time - previous > MAX_GAP_MS:
                candidate, latched, neutral_frames, last_action = None, False, 0, -np.inf
            previous = time
            label = labels[winner]
            if label == "background" or score < trigger_threshold(label):
                candidate = None
                neutral_frames += 1
                if neutral_frames >= 3:
                    latched = False
                continue
            neutral_frames = 0
            if time - last_action < 1000 or latched:
                candidate = None
                continue
            if candidate != label:
                candidate = label
                continue
            candidate, latched, last_action = None, True, time
            if label == clip.label and not matched and -120 <= time - clip.end_ms <= 250:
                matched = True
            else:
                false_trigger = True
        result[clip.label]["correct"] += int(matched or (clip.label == "background" and not false_trigger))
        result[clip.label]["clips_with_false_trigger"] += int(false_trigger)
    return result


def write_curves(history, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, key, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy loss", "Window accuracy")):
        for name in ("train", "validation"):
            axis.plot(range(1, len(history) + 1), [row[name][key] for row in history], label=name.capitalize())
        axis.set(xlabel="Epoch", title=title)
        axis.legend()
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)


def train(args):
    if args.epochs < 1:
        raise ValueError("epochs must be at least one")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    clips = read_datasets(resolve_dataset_paths(args.datasets))
    labels = ["background", *sorted({clip.label for clip in clips} - {"background"})]
    splits = grouped_split(clips, labels, args.group_by, args.seed)
    sets = [windows(split, labels, augment=index == 0) for index, split in enumerate(splits)]
    loader = DataLoader(TensorDataset(*sets[0]), batch_size=32, shuffle=True)
    model = GestureMLP(len(labels))
    counts = torch.bincount(sets[0][1], minlength=len(labels)).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (len(labels) * counts))
    evaluation_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        train_result = evaluate(model, sets[0], labels, evaluation_loss)
        validation = evaluate(model, sets[1], labels, evaluation_loss)
        history.append({"epoch":epoch, "train":train_result, "validation":validation})
        metric = (validation["macro_f1"], -validation["loss"])
        if best is None or metric > best[0]:
            best = (metric, epoch, {key: value.clone() for key, value in model.state_dict().items()})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:>3}  train loss {train_result['loss']:.4f}  validation F1 {validation['macro_f1']:.3f}")
    model.load_state_dict(best[2])
    testing = evaluate(model, sets[2], labels, evaluation_loss)
    triggers = evaluate_triggers(model, splits[2], labels)
    report = {
        "labels": labels, "split_group": args.group_by, "seed": args.seed, "best_epoch": best[1],
        "parameters": count_parameters(model),
        "splits": {
            name: {
                "clips": len(split), "percent": 100 * len(split) / len(clips),
                "by_label": dict(Counter(clip.label for clip in split)),
                "groups": sorted({getattr(clip, args.group_by) for clip in split}),
                "sample_ids": [clip.id for clip in split],
            }
            for name, split in zip(("train", "validation", "test"), splits)
        },
        "thresholds": {label: trigger_threshold(label) for label in labels if label != "background"},
        "test_windows": testing, "test_clip_replay": triggers, "history": history,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "gesture-model.json").write_text(json.dumps(model.browser_model(labels), separators=(",", ":")) + "\n")
    torch.save({"state_dict": model.state_dict(), "labels": labels}, args.out / "gesture-model.pt")
    write_curves(history, args.out)
    print("Clip split:", ", ".join(
        f"{name} {part['clips']} ({part['percent']:.1f}%)" for name, part in report["splits"].items()
    ))
    print(f"Test window accuracy: {testing['accuracy']:.1%}  macro F1: {testing['macro_f1']:.3f}")
    for label, row in triggers.items():
        print(f"{label}: {row['correct']}/{row['clips']} correct clips, {row['clips_with_false_trigger']} with false triggers")
    print(f"Saved model, metrics and training curves to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", help="gesture JSON files, folders, or wildcard patterns")
    parser.add_argument("--out", type=Path, default=Path("gesture-results"))
    parser.add_argument("--group-by", choices=("participant", "session", "id"), default="participant")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    try:
        train(arguments)
    except ValueError as error:
        parser.exit(2, f"Training data error: {error}\n")
