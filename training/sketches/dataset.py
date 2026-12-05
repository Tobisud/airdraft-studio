"""Read reviewed AirDraft exports and remove repeated sketch IDs."""
import csv
import json

import numpy as np

from model import LABELS


def load_samples(paths, allowed_labels=LABELS):
    """Keep one record per sketch ID and surface conflicts before fitting."""
    records = {}
    duplicate_count = 0
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or payload.get("format") != "airdraft-sketches-v1":
            raise ValueError(f"{path}: expected an AirDraft dataset JSON export.")
        samples = payload.get("samples")
        if not isinstance(samples, list):
            raise ValueError(f"{path}: missing samples array.")
        for index, sample in enumerate(samples, 1):
            if not isinstance(sample, dict):
                raise ValueError(f"{path}: sample {index} is not an object.")
            sample_id, label = sample.get("id"), sample.get("label")
            session = sample.get("sessionId")
            if not isinstance(sample_id, str) or not sample_id or label not in allowed_labels:
                raise ValueError(f"{path}: sample {index} has an invalid ID or label.")
            if not isinstance(session, str) or not session:
                raise ValueError(f"{path}: sample {sample_id} has no session ID.")
            previous = records.get(sample_id)
            if previous is not None:
                old, old_path = previous
                if any(old.get(key) != sample.get(key) for key in ("label", "strokes", "canvas", "sessionId")):
                    raise ValueError(f"Conflicting sketch {sample_id} in {old_path} and {path}. "
                                     "Resolve its label or duplicate record before training.")
                duplicate_count += 1
            else:
                records[sample_id] = (sample, path)
    if not records:
        raise ValueError("The exports contain no sketches.")
    return [sample for sample, _ in records.values()], duplicate_count


def read_split(path, samples, *, require_heldout_session=True):
    sample_by_id = {sample["id"]: i for i, sample in enumerate(samples)}
    splits = {"train": [], "validation": [], "test": []}
    used = set()
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required = {"sketch_id", "split", "label", "session_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Split manifest is missing a required column.")
        for row in reader:
            identity = row["sketch_id"]
            if identity in used or identity not in sample_by_id or row["split"] not in splits:
                raise ValueError("Split manifest has an unknown or repeated sketch.")
            i = sample_by_id[identity]
            sample = samples[i]
            if row["label"] != sample["label"] or row["session_id"] != sample["sessionId"]:
                raise ValueError(f"Sketch {identity} does not match the saved label and session.")
            used.add(identity)
            splits[row["split"]].append(i)
    if len(used) != len(samples) or not all(splits.values()):
        raise ValueError("The manifest must assign every sketch to a nonempty split.")
    if require_heldout_session:
        test_sessions = {samples[i]["sessionId"] for i in splits["test"]}
        if any(samples[i]["sessionId"] in test_sessions for name in ("train", "validation") for i in splits[name]):
            raise ValueError("The held-out test session overlaps training or validation.")
    return {name: np.asarray(indices) for name, indices in splits.items()}
