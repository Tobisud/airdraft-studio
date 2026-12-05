# AirDraft Studio

AirDraft Studio turns mouse, touch, or webcam sketches into 3D models. Its drawing classifier recognizes eight classes, including car and sailboat. A separate hand-gesture model handles the camera shortcuts.

## Run the app

Extract the ZIP and run this command from the `AirDraft-Studio` folder with Python 3 installed.

```sh
python -m http.server 8000 --directory dist
```

Open [AirDraft Studio](http://localhost:8000/), load an example or draw a sketch, and select **Generate 3D**. With the camera enabled, hold a thumb–index pinch to draw and release to hover. The browser downloads Three.js, MediaPipe, and OpenCV.js from public CDNs. Camera frames are processed locally. The app needs no API key or GPU server.

The app also includes [sketch collection](http://localhost:8000/collect.html), [sketch review](http://localhost:8000/review.html), and [gesture collection](http://localhost:8000/gestures.html).

| Folder | Contents |
|---|---|
| `dist/` | Browser app, eight 3D templates, and the deployed model weights |
| [`python/`](python/README.md) | OpenCV and MediaPipe desktop app with manual Stick Figure and House modes |
| [`training/sketches/`](training/sketches/README.md) | One dataset and split for all eight classes, Python trainers, and the three model comparison |
| [`training/gestures/`](training/gestures/README.md) | Recordings, code, and results for the deployed Snap fine-tune |
| [`docs/`](docs/eight-class-comparison.tex) | IEEEtran Experiments subsection for the eight-class comparison |

The browser app comes from [AirDraft Studio commit `5d5fb64`](https://github.com/Tobisud/airdraft-studio/commit/5d5fb64ead307490f32fb5cd8ef8c9aed3f2c32a).

[Open the live demo](https://airdraft-studio.aridalbum16.chatgpt.site/?demo=car)
