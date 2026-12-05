# Eight-class sketch classifier results

All three models used the same 251-sketch dataset and split. The split assigned 140 sketches to training, 36 to validation, and 75 to testing.

| Model | Correct on test | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Small CNN | 69/75 | 92.0% | 0.9181 |
| HOG + linear SVM | 70/75 | 93.3% | 0.9382 |
| MobileNetV3-Small | 72/75 | 96.0% | 0.9563 |

[Comparison figure (PDF)](model-comparison.pdf) · [Comparison figure (PNG)](model-comparison.png)

- [metrics.json](metrics.json) contains the split, overall and class-level metrics, and all three confusion matrices.
- [test-predictions.csv](test-predictions.csv) aligns each model's prediction with the reviewed label on the same 75 test sketches.
- [CNN training curves](cnn-training-curves.png) and [MobileNet training curves](mobilenet-training-curves.png) show epoch accuracy, loss, and gradient norms. Their epoch logs are in [cnn-epochs.csv](cnn-epochs.csv) and [mobilenet-epochs.csv](mobilenet-epochs.csv). The SVM results use the final solver fit.
- Checkpoints are [sketch-cnn.pt](sketch-cnn.pt), [hog-svm.joblib](hog-svm.joblib), and [mobilenet-v3-small.pt](mobilenet-v3-small.pt).

Place this folder at `training/sketches/results/`. The consolidated folder puts the CNN checkpoint at `training/sketches/results/sketch-cnn.pt`.
