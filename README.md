# AirDraft Studio

A static browser app that turns fingertip drawings into 3D geometry. Serve the `dist` directory on HTTPS or run `python3 -m http.server 8000 --directory dist` and open `http://localhost:8000`. The pinned Three.js and MediaPipe assets are downloaded from public CDNs. Video frames are processed locally.

## Try it

1. Use **Auto detect** for stick figures, houses, fish, birds, trees, flowers, cars, and sailboats. Draw your own sketch or click **Load example**.
2. For webcam input, enable the camera, show one hand, and pinch your index finger to your thumb to draw. Release to lift the pen. Mouse and touch work without a camera.
3. Click **Generate 3D**. In Auto detect mode, a 64×64 classifier predicts the category and displays its model score. Drag to orbit, or export an OBJ.

## Camera shortcuts and expanded preview

**Gesture shortcuts** start enabled when you turn on the camera. Snap to generate a model. To clear the sketch, close your open hand into a fist and flick it away. **Undo** restores the sketch. With a model ready, make a fist and spread your fingers in place to expand the preview. In the expanded view, sweep one open hand back and forth to close it.

The corner camera view follows the expanded preview. Pinch and drag to orbit, or slowly change the gap between your thumb and index finger to zoom. Sideways open-hand motion briefly pauses zoom.

Open [the gesture collector](dist/gestures.html) to record hand-landmark clips and see [gesture training](training/gestures/README.md) for the Python code and checkpoint.

## Pipeline options

| Pipeline | Steps | Public model or data |
| --- | --- | --- |
| Direct geometry (implemented) | MediaPipe `VIDEO` landmarks → index fingertip (8) and thumb tip (4) → smoothed, mirrored coordinates and palm-relative pinch hysteresis → 2D stroke paths → rounded stroke volumes blended into a clay figure, or a fitted gable extruded with fixed proportional depth. | [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js) |
| Classify and fit a template (implemented) | Rasterize normalized strokes → classify one of eight sketch categories with the Small CNN → select a 3D template and fit its proportions or pose. | [AirDraft classifier and model comparison](training/README.md) |
| Generate a reference and reconstruct | Condition Stable Diffusion 1.5 with ControlNet Scribble using the sketch and an object prompt → render one centered object with a clean background → remove background → run TripoSR on a GPU → inspect and export the predicted mesh. | [ControlNet Scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble), [TripoSR weights](https://huggingface.co/stabilityai/TripoSR) |

Stick figure mode loads the bundled StickMan rig and poses its arms and legs from detected sketch joints. If the default model cannot load, the browser can still build the procedural clay figure. The gray house preview scales the approved template, including its rounded roof, chimney, and door, to the outline’s width and height. The template provides depth. A procedural gable serves as the fallback if the asset cannot load. The generative mesh pipeline is a design option. For evaluation, record average frame time, pinch start/stop accuracy, and output fit across held-out sketches and lighting conditions.

## Collect labeled sketches

Open `collect.html` on the HTTPS site or a localhost preview. Allow camera access, move your index fingertip with your fingers apart to aim, then pinch your thumb and index finger to draw. Release to move between strokes. Mouse, pen, and touch are also supported.

Choose the drawing's label and save it before starting the next sketch. Export the dataset as JSON. Each record contains a label, canvas dimensions, and ordered strokes with normalized coordinates and an input source. To rasterize at the original aspect ratio, multiply x by the saved canvas width and y by the saved height before fitting the bounding box into the training raster. The anonymous session ID helps group related sketches for splitting. Use different browser sessions for different drawers and keep each drawer's sessions together when evaluating. Camera frames are processed locally and are never saved in the dataset.

## Python desktop version

See [the Python setup guide](python/README.md) for the OpenCV and MediaPipe desktop app.

## Browser classifier

Auto detect uses the trained AirDraft Small CNN. The browser loads pinned OpenCV.js to rasterize sketches the same way as the Python trainer, then runs inference locally. The displayed score is the CNN's uncalibrated softmax output. Drawings outside the eight supported classes can still receive a prediction.

See the [three-model training report](training/README.md) for the trained checkpoints, Python scripts, held-out test results, and training plots. From the repository root, regenerate the browser weights with PyTorch installed and the command below.

```sh
python scripts/export_sketch_cnn.py training/results-sailboat/sketch-cnn.pt dist/assets/sketch-cnn-v2.bin
```
