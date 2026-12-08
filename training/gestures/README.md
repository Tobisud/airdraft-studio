# Hand gesture classification

AirDraft Studio recognizes Snap, Clear, Expand Preview, Exit Preview, and No Action from webcam hand landmarks.

- [Gesture data](data/) contains the 131 landmark recordings. The four original session exports are in [data/prior](data/prior/) and the 20 additional Snap clips are in [data/new-snap.json](data/new-snap.json). [data/prior-split.json](data/prior-split.json) records the original split.
- [Model comparison](comparison/README.md) compares the deployed Snap-fine-tuned MLP with the temporal CNN and GRU on the same 22 held-out clips. It includes checkpoints, a fixed split, metrics, per-clip results, and the training curves.
- The separate five-fold Snap fine-tuning study is documented by its [replay graph](snap-replay-comparison.png) and [per-clip events](snap-replay-events.csv).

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
