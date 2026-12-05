# Hand gesture classifier comparison

This benchmark compares a freshly trained MLP, temporal CNN, and GRU on the same 131 clips. The three models use the same landmark features, training procedure, fixed split, and replay thresholds.

| Split | Clips | Share |
|---|---:|---:|
| Training | 90 | 68.7% |
| Validation | 19 | 14.5% |
| Test | 22 | 16.8% |

| Model | Test window accuracy | Macro F1 | Clean clips | Clips with an invalid trigger |
|---|---:|---:|---:|---:|
| MLP | 63/64 (98.4%) | 0.9758 | 10/22 | 3/22 |
| Temporal CNN | 64/64 (100.0%) | 1.0000 | 10/22 | 11/22 |
| GRU | 63/64 (98.4%) | 0.9798 | 13/22 | 8/22 |

The GRU had the most clean clips and recognized 4 of 6 Snap clips on time. The MLP had the fewest clips with an invalid trigger. All three left the 7 No Action test clips quiet in both the drawing workspace and the expanded preview replay.

[Comparison graph (PDF)](gesture-model-comparison.pdf) · [Training curves](training-curves.png) · [Metrics](metrics.json) · [Per-clip replay results](test-clip-results.csv)

## Method

Each model sees a 720 ms landmark window resampled to 24 frames. Training uses the same finish windows, No Action examples, mirrored inputs, class-weighted cross-entropy, AdamW learning rate of 0.001, and 45 epochs. The checkpoint is selected by mean clean replay rate across classes on the validation set. Ties favor fewer invalid triggers, then higher window macro F1 and lower validation loss.

Window accuracy evaluates the marked finish window for each command and up to seven windows for each No Action clip. A full command clip is clean when exactly one correct trigger fires from 120 ms before to 250 ms after the marked finish. No Action clips must produce no triggers. The comparison replays the model and command timing in Python using the same confidence thresholds for each model. It measures performance on recorded clips, with No Action windows originating from seven clips and sessions represented across the split. Results describe this split and seed.

## Reproduce

Extract this folder into `training/gestures/` next to the existing trainer and data. From `training/gestures/`, run:

```sh
python -m pip install -r requirements.txt
python -m comparison.benchmark data/prior data/new-snap.json --out comparison-rerun
```

The run saves three PyTorch checkpoints, the clip assignments, metrics, and plots. The new MLP is a from-scratch benchmark checkpoint. The deployed MLP is the separate Snap fine-tune in `training/gestures/checkpoints/mlp.pt`.
