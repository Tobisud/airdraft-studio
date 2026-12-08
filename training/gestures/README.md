# Hand gesture classification

<<<<<<< HEAD
This benchmark compares the deployed Snap-fine-tuned MLP with a temporal CNN and GRU trained from scratch. All three are evaluated on the same held-out clips using the same landmark features and replay thresholds.
=======
AirDraft Studio recognizes Snap, Clear, Expand Preview, Exit Preview, and No Action from webcam hand landmarks.
>>>>>>> e86ed47cc853b2e01e9e626714dc81d025cb1801

- [Gesture data](data/) contains the 131 landmark recordings. The four original session exports are in [data/prior](data/prior/) and the 20 additional Snap clips are in [data/new-snap.json](data/new-snap.json). [data/prior-split.json](data/prior-split.json) records the original split.
- [Model comparison](comparison/README.md) compares the deployed Snap-fine-tuned MLP with the temporal CNN and GRU on the same 22 held-out clips. It includes checkpoints, a fixed split, metrics, per-clip results, and the training curves.
- The separate five-fold Snap fine-tuning study is documented by its [replay graph](snap-replay-comparison.png) and [per-clip events](snap-replay-events.csv).

<<<<<<< HEAD
| Model | Test window accuracy | Macro F1 | Clean clips | Clips with an invalid trigger |
|---|---:|---:|---:|---:|
| Snap-fine-tuned MLP | 59/64 (92.2%) | 0.9226 | 13/22 | 8/22 |
| Temporal CNN | 64/64 (100.0%) | 1.0000 | 10/22 | 11/22 |
| GRU | 63/64 (98.4%) | 0.9798 | 13/22 | 8/22 |

| Gesture | Snap-fine-tuned MLP | Temporal CNN | GRU |
|---|---:|---:|---:|
| Snap | 3/6 | 2/6 | 4/6 |
| Clear | 1/2 | 0/2 | 0/2 |
| Expand | 1/2 | 0/2 | 1/2 |
| Exit Preview | 1/5 | 1/5 | 1/5 |
| No Action | 7/7 | 7/7 | 7/7 |

The Snap-fine-tuned MLP and GRU tied on clean full-clip replay. The temporal CNN achieved the highest window accuracy. All three left the seven No Action clips quiet in both the drawing workspace and expanded preview replay.

[Comparison graph (PDF)](gesture-model-comparison.pdf) · [Training curves](training-curves.png) · [Metrics](metrics.json) · [Per-clip replay results](test-clip-results.csv)

## Method

The included MLP is the deployed checkpoint from fold 1 of the Snap fine-tuning study. That run started with the pre-Snap MLP, trained its final layer, and selected epoch 6 using the validation clips. The temporal CNN and GRU were trained from scratch for 45 epochs. Their checkpoints were selected using the mean clean replay rate across validation classes, with invalid trigger count, window macro F1, and loss used to break ties. The [learning curves](training-curves.png) show the original MLP fine-tuning history and the two from-scratch runs.

Each model receives a 720 ms window resampled to 24 frames. Window accuracy evaluates one window ending at the marked finish for each command clip and up to seven windows from each No Action clip. A command clip is clean when exactly one correct shortcut fires from 120 ms before to 250 ms after the marked finish. A No Action clip is clean when no shortcut fires. An invalid trigger can be early, late, a duplicate, or the wrong command. Results describe this fixed test split. Some recording sessions contribute to multiple splits.

## Reproduce

For a ZIP download, extract it into `training/gestures/` so the Python modules sit alongside `comparison/`. Place the gesture recordings in `training/gestures/data/`. Run the commands from `training/gestures/`.

```sh
python -m pip install -r requirements.txt
python -m comparison.benchmark data/prior data/new-snap.json --out comparison-rerun
```

The script loads the deployed checkpoint from `comparison/mlp.pt` and its original training history from `comparison/mlp-training.json`. It retrains the temporal CNN and GRU and evaluates all three checkpoints on the split in `comparison/split.json`.
=======
Run the benchmark from `training/gestures/`. The five Python modules and `requirements.txt` belong beside `comparison/` and `data/`.

```text
training/gestures/
  compare_architectures.py
  model.py
  temporal_models.py
  train.py
  train_replay.py
  requirements.txt
  comparison/
    benchmark.py
  data/
```

From `training/gestures/`, install the dependencies and run:

~~~sh
python -m pip install -r requirements.txt
python -m comparison.benchmark data/prior data/new-snap.json --out comparison-rerun
~~~
>>>>>>> e86ed47cc853b2e01e9e626714dc81d025cb1801
