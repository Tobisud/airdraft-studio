# Sketch classification

[sketches.json](data/sketches.json) contains the 251 drawings used for the final comparison. [split.csv](data/split.csv) assigns each drawing to training, validation, or test. Car and sailboat are two labels in the same dataset. The Small CNN used by the app learned all eight classes in a single training run.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Stick figure | 20 | 5 | 10 | 35 |
| House | 20 | 5 | 10 | 35 |
| Fish | 20 | 5 | 10 | 35 |
| Bird | 12 | 3 | 10 | 25 |
| Tree | 20 | 6 | 10 | 36 |
| Flower | 20 | 5 | 10 | 35 |
| Car | 16 | 4 | 10 | 30 |
| Sailboat | 12 | 3 | 5 | 20 |
| **Total** | **140 (55.8%)** | **36 (14.3%)** | **75 (29.9%)** | **251** |

All three models use the same split. The sailboat test drawings were made with the camera. The sailboat training and validation drawings were made with a mouse by the same drawer in the same session. Sailboat scores therefore measure performance across input methods for that drawer.

| Model | Test accuracy | Macro F1 | Sailboat recall |
|---|---:|---:|---:|
| Small CNN | 69/75 (92.0%) | 0.9181 | 5/5 |
| HOG + linear SVM | 70/75 (93.3%) | 0.9382 | 5/5 |
| MobileNetV3-Small | 72/75 (96.0%) | 0.9563 | 5/5 |

The Small CNN trains from scratch on 64×64 grayscale rasters using affine augmentation, weighted cross-entropy, and AdamW. The SVM uses HOG features from those rasters. MobileNetV3-Small uses frozen ImageNet features and trains a linear head. Results include accuracy, loss, and gradient norms over training. See the [CNN and SVM results](results/cnn-svm/) and [MobileNet results](results/mobilenet/).

## Reproduce the comparison

From this folder, use Python 3.12 with a virtual environment. Install the CPU builds of PyTorch 2.9.1 and Torchvision 0.24.1 for your platform, then install the other dependencies and run the trainers.

```sh
python -m pip install -r requirements.txt
python train.py data/sketches.json --split data/split.csv --out reproduced-cnn-svm
python train_mobilenet.py data/sketches.json --split data/split.csv --allow-test-session-overlap --out reproduced-mobilenet
```

MobileNet downloads its ImageNet weights on the first run. `--allow-test-session-overlap` allows the recorded split for sailboat, where mouse and camera drawings share a session. The included checkpoints can be loaded without running training again.

From the project root, export the saved Small CNN to the browser format with:

```sh
python scripts/export_sketch_cnn.py training/sketches/results/cnn-svm/sketch-cnn.pt dist/assets/sketch-cnn-v2.bin
```
