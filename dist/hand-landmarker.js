export async function createHandLandmarker() {
  const base = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
  const {FilesetResolver, HandLandmarker} = await import(base + '/vision_bundle.mjs');
  const vision = await FilesetResolver.forVisionTasks(base + '/wasm');
  return HandLandmarker.createFromOptions(vision, {
    baseOptions:{
      modelAssetPath:'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    },
    runningMode:'VIDEO',
    numHands:1
  });
}
