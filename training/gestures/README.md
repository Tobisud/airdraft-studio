# Hand gesture classification

The browser uses a five-class multilayer perceptron with 51,637 parameters. MediaPipe tracks 21 hand landmarks. AirDraft resamples 720 ms of landmark motion to 24 frames and predicts Snap, Clear, Expand, Exit Preview, or No Action. The deployed Python checkpoint is in [checkpoints/mlp.pt](checkpoints/mlp.pt). The [browser weights](../../dist/assets/gesture-model.json) contain the same checkpoint. Exit uses a confidence threshold of 0.72 in the expanded preview.

## Capture training clips

Run the app from the repository root and open [the collector](http://localhost:8000/gestures.html).

```sh
python -m http.server 8000 --directory dist
```

Choose a class and record one gesture per clip. Mark **Gesture finish** at the end of the movement and keep your hand visible for about half a second afterward. For No Action, capture regular drawing pinches, preview zoom and orbit, and incomplete gestures. Use a consistent anonymous participant code across sessions. The collector exports landmarks and timestamps. It does not export webcam video or audio.

## Train and compare

Install the dependencies and pass your gesture JSON files directly or put them in one folder.

```sh
python -m pip install -r training/gestures/requirements.txt
python training/gestures/train.py gesture-data --out gesture-results
```

By default, training holds out entire participants and targets a 70% training, 15% validation, and 15% test split. Use `--group-by session` for a single-person test across three or more sessions, or `--group-by id` for a preliminary split of clips from one session. Each split needs examples of every class. The trainer saves weights, training curves, and the held-out window and command-replay metrics.

[train_replay.py](train_replay.py) compares how different window sampling and checkpoint selection affect continuous replay. [compare_architectures.py](compare_architectures.py) compares the MLP with a temporal CNN and GRU using the same clips. [finetune_exit.py](finetune_exit.py) fine-tunes a previous MLP checkpoint while keeping its validation and test clips separate.

Copy a model exported as `gesture-model.json` into `dist/assets/` to try it in a local copy of the app.
