import {createHandLandmarker} from './hand-landmarker.js';
import {gestureFeatures, gesturePoints, WINDOW_MS} from './gesture-classifier.js';

const byId = id => document.getElementById(id);
const video = byId('gesture-video');
const canvas = byId('gesture-review');
const ctx = canvas.getContext('2d');
const camera = byId('gesture-camera');
const participant = byId('gesture-participant');
const label = byId('gesture-label');
const record = byId('record-gesture');
const save = byId('save-gesture');
const scrub = byId('gesture-position');
const exportButton = byId('export-gestures');
const undo = byId('undo-gesture-save');
const status = byId('gesture-collection-status');
const cameraStatus = byId('gesture-camera-status');
const instructions = {
  snap: 'On “Go”, snap once using your thumb and middle finger. Keep the whole hand in view.',
  clear: 'Start with your hand open. On “Go”, make a fist, then flick it away while keeping it in view.',
  expand: 'On “Go”, make a fist and spread your fingers in place. Keep your wrist steady.',
  exit_preview: 'On “Go”, brush one open hand quickly back and forth. Keep the hand visible after the sweep.',
  background: 'Hover, draw with a pinch, rotate or zoom, or record an incomplete gesture.'
};
const names = {
  snap:'Snap', clear:'Clear', expand:'Expand 3D view', exit_preview:'Exit expanded view', background:'No action'
};
const fingers = [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[0,17,18,19,20],[13,17]];
const samples = [];
const session = crypto.randomUUID();
const READY_MS = 2000;
const GO_MS = 3000;

let stream = null;
let landmarker;
let cameraReady = false;
let frameRequest;
let capture = null;
let review = null;
let lastVideoTime = -1;

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function updateControls() {
  record.hidden = Boolean(review);
  record.disabled = !cameraReady || capture !== null || !participant.value.trim();
  participant.disabled = Boolean(capture || review || samples.length);
  label.disabled = Boolean(capture || review);
  byId('gesture-review-actions').hidden = !review;
  byId('gesture-scrub').hidden = !review || review.label === 'background';
  video.hidden = !cameraReady || Boolean(review);
  canvas.hidden = !review;
  exportButton.disabled = undo.disabled = !samples.length || Boolean(capture || review);
  byId('gesture-counts').replaceChildren(...Object.entries(names).flatMap(([key, name]) => {
    const title = document.createElement('dt');
    const count = document.createElement('dd');
    title.textContent = name;
    count.textContent = samples.filter(sample => sample.label === key).length;
    return [title, count];
  }));
}

function drawReview() {
  const frameIndex = Number(scrub.value);
  const frame = review.frames[frameIndex];
  const x = i => (1 - frame.points[3 * i] / review.aspect) * canvas.width;
  const y = i => frame.points[3 * i + 1] * canvas.height;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 4;
  ctx.strokeStyle = '#c8b6ff';
  ctx.fillStyle = '#f5f3ff';
  for (const finger of fingers) {
    ctx.beginPath();
    ctx.moveTo(x(finger[0]), y(finger[0]));
    for (const i of finger.slice(1)) ctx.lineTo(x(i), y(i));
    ctx.stroke();
  }
  for (let i = 0; i < 21; i++) {
    ctx.beginPath();
    ctx.arc(x(i), y(i), 5, 0, Math.PI * 2);
    ctx.fill();
  }
  byId('gesture-time').value = ((frame.t - READY_MS) / 1000).toFixed(2) + ' s';
  save.disabled = !review.validEnds.includes(frameIndex);
  if (review.label !== 'background') {
    status.textContent = save.disabled
      ? 'Tracking dropped near this frame. Choose a tracked finish or retake.'
      : 'Set the timeline to the frame where your gesture finishes, then save.';
  }
}

function finishCapture() {
  const current = capture;
  capture = null;
  const validEnds = current.frames.flatMap(({t}, i) =>
    t >= READY_MS && gestureFeatures(current.frames, t) ? [i] : []
  );
  if (validEnds.length < 5) {
    status.textContent = 'The hand was hard to track. Keep it in frame for the full recording and try again.';
    updateControls();
    return;
  }
  review = {...current, validEnds};
  const targetTime = READY_MS + (review.label === 'snap' ? 470 : 900);
  const nearest = validEnds.reduce((best, i) =>
    Math.abs(review.frames[i].t - targetTime) < Math.abs(review.frames[best].t - targetTime) ? i : best
  );
  scrub.min = validEnds[0];
  scrub.max = validEnds.at(-1);
  scrub.value = nearest;
  canvas.width = Math.round(canvas.height * review.aspect);
  drawReview();
  if (review.label === 'background') status.textContent = 'Save this no-action clip or retake it.';
  updateControls();
}

function loop(now) {
  if (!cameraReady) return;
  if (capture && now - capture.start >= READY_MS + GO_MS) finishCapture();
  if (video.readyState >= 2 && lastVideoTime !== video.currentTime) {
    lastVideoTime = video.currentTime;
    try {
      const {landmarks} = landmarker.detectForVideo(video, now);
      const aspect = video.videoWidth / video.videoHeight;
      const points = gesturePoints(landmarks[0], aspect);
      if (capture) {
        const t = now - capture.start;
        if (points) capture.frames.push({t,points});
        setText(cameraStatus, t < READY_MS ? `Get ready · ${Math.ceil((READY_MS - t) / 1000)}` : 'Go');
      } else {
        setText(cameraStatus, review ? 'Reviewing sample' : points ? 'Hand detected' : 'Show one hand');
      }
    } catch (error) {
      stopCamera();
      status.textContent = 'Hand tracking stopped. Enable the camera to retry.';
      console.error(error);
      return;
    }
  }
  frameRequest = requestAnimationFrame(loop);
}

function stopCamera() {
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  cancelAnimationFrame(frameRequest);
  cameraReady = false;
  capture = null;
  camera.textContent = 'Enable camera';
  cameraStatus.textContent = 'Camera off';
  updateControls();
}

camera.addEventListener('click', async () => {
  if (cameraReady) {
    stopCamera();
    if (!review) status.textContent = 'Camera is off. Saved clips can still be exported.';
    return;
  }
  camera.disabled = true;
  cameraStatus.textContent = 'Starting camera…';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera needs HTTPS or localhost.');
    stream = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}, audio:false});
    video.srcObject = stream;
    await video.play();
    landmarker ??= await createHandLandmarker();
    cameraReady = true;
    lastVideoTime = -1;
    camera.textContent = 'Stop camera';
    if (!review) status.textContent = 'Enter a participant code and choose a sample label.';
    updateControls();
    frameRequest = requestAnimationFrame(loop);
  } catch (error) {
    stopCamera();
    status.textContent = error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow it in your browser and retry.'
      : 'Camera or hand tracker unavailable. Check your connection and camera.';
    console.error(error);
  } finally {
    camera.disabled = false;
  }
});

record.addEventListener('click', () => {
  capture = {
    start:performance.now(), label:label.value, aspect:video.videoWidth / video.videoHeight, frames:[]
  };
  status.textContent = instructions[label.value];
  updateControls();
});
scrub.addEventListener('input', drawReview);
save.addEventListener('click', () => {
  const {aspect, frames} = review;
  const endMs = review.label === 'background' ? null : frames[Number(scrub.value)].t;
  samples.push({id:crypto.randomUUID(), label:review.label, endMs, aspect, frames});
  review = null;
  status.textContent = 'Sample saved.';
  updateControls();
});
byId('retake-gesture').addEventListener('click', () => {
  review = null;
  status.textContent = 'Ready to retake.';
  updateControls();
});
undo.addEventListener('click', () => {
  samples.pop();
  status.textContent = 'Last saved sample removed.';
  updateControls();
});
exportButton.addEventListener('click', () => {
  const dataset = {format:'airdraft-gestures-v1', participant:participant.value.trim(), session, samples};
  const url = URL.createObjectURL(new Blob([JSON.stringify(dataset)],{type:'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = `airdraft-gestures-${session.slice(0,8)}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = 'Gesture dataset exported.';
});
label.addEventListener('change', () => { byId('gesture-label-help').textContent = instructions[label.value]; });
participant.addEventListener('input', updateControls);
window.addEventListener('pagehide', stopCamera);
byId('gesture-label-help').textContent = instructions[label.value];
updateControls();
