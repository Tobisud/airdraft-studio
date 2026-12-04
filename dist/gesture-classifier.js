export const WINDOW_MS = 720;
const FRAME_COUNT = 24;
const POINT_VALUES = 63;
const FEATURE_COUNT = POINT_VALUES + 3;
const MAX_GAP_MS = 160;
const PREDICTION_INTERVAL_MS = 40;
const MLP_FORMAT = 'airdraft-gesture-mlp-v1';
const GRU_FORMAT = 'airdraft-gesture-gru-v1';

const palmSize = points => Math.hypot(points[27] - points[0], points[28] - points[1]);

export function gesturePoints(hand, aspect) {
  if (!hand || !Number.isFinite(aspect) || aspect <= 0) return null;
  const points = hand.flatMap(({x,y,z}) => [x * aspect, y, z * aspect]);
  if (points.length !== POINT_VALUES || !points.every(Number.isFinite) || palmSize(points) <= .015) return null;
  return points;
}

export function gestureFeatures(frames, end) {
  const start = end - WINDOW_MS;
  const firstIndex = frames.findIndex(frame => frame.t >= start);
  const first = frames[firstIndex];
  if (!first || first.t - start > MAX_GAP_MS || end - frames.at(-1).t > 1) return null;
  if (firstIndex === 0 && first.t > start) return null;

  const features = new Float32Array(FRAME_COUNT * FEATURE_COUNT);
  const points = new Float64Array(POINT_VALUES);
  let anchorX, anchorY, anchorScale;
  let right = Math.max(1, firstIndex);
  for (let i = 0; i < FRAME_COUNT; i++) {
    const time = start + WINDOW_MS * i / (FRAME_COUNT - 1);
    while (right < frames.length - 1 && frames[right].t < time) right++;
    const a = frames[right - 1];
    const b = frames[right];
    if (!b || b.t - a.t > MAX_GAP_MS) return null;
    const mix = (time - a.t) / (b.t - a.t);
    if (!(mix >= 0 && mix <= 1 + 1e-9)) return null;
    for (let j = 0; j < POINT_VALUES; j++) points[j] = a.points[j] + mix * (b.points[j] - a.points[j]);
    const scale = palmSize(points);
    if (scale <= .015) return null;
    const [x,y,z] = points;
    if (i === 0) {
      anchorX = x;
      anchorY = y;
      anchorScale = scale;
    }
    const offset = i * FEATURE_COUNT;
    for (let j = 0; j < POINT_VALUES; j += 3) {
      features[offset + j] = (points[j] - x) / scale;
      features[offset + j + 1] = (points[j + 1] - y) / scale;
      features[offset + j + 2] = (points[j + 2] - z) / scale;
    }
    features[offset + POINT_VALUES] = (x - anchorX) / anchorScale;
    features[offset + POINT_VALUES + 1] = (y - anchorY) / anchorScale;
    features[offset + POINT_VALUES + 2] = Math.log(scale / anchorScale);
  }
  return features;
}

function readAffine(layer, inputSize, outputSize = layer?.bias?.length) {
  if (!Number.isInteger(outputSize) || outputSize < 1 ||
      !Array.isArray(layer?.bias) || layer.bias.length !== outputSize || !layer.bias.every(Number.isFinite) ||
      !Array.isArray(layer.weights) || layer.weights.length !== inputSize * outputSize ||
      !layer.weights.every(Number.isFinite)) throw new Error('Invalid gesture model weights.');
  return {weights:Float32Array.from(layer.weights), bias:Float32Array.from(layer.bias), inputSize};
}

export function readGestureModel(model) {
  if (![MLP_FORMAT, GRU_FORMAT].includes(model?.format) || model.windowMs !== WINDOW_MS ||
      model.frames !== FRAME_COUNT || model.features !== FEATURE_COUNT ||
      !Array.isArray(model.labels) || model.labels[0] !== 'background' ||
      model.labels.length < 2 || model.labels.some(label => typeof label !== 'string') ||
      new Set(model.labels).size !== model.labels.length) {
    throw new Error('Unsupported gesture model.');
  }
  if (model.format === GRU_FORMAT) {
    const {hiddenSize, inputGates, recurrentGates, output} = model;
    if (!Number.isInteger(hiddenSize) || hiddenSize < 1) throw new Error('Invalid GRU hidden size.');
    return {labels:model.labels, recurrent:{
      inputGates:readAffine(inputGates, FEATURE_COUNT, hiddenSize * 3),
      recurrentGates:readAffine(recurrentGates, hiddenSize, hiddenSize * 3),
      output:readAffine(output, hiddenSize * 2, model.labels.length)
    }};
  }
  if (!Array.isArray(model.layers) || model.layers.length !== 3) throw new Error('Unsupported gesture model.');
  let size = FRAME_COUNT * FEATURE_COUNT;
  const layers = model.layers.map(layer => {
    const parsed = readAffine(layer, size);
    size = parsed.bias.length;
    return parsed;
  });
  if (size !== model.labels.length) throw new Error('Mismatched gesture labels.');
  return {labels:model.labels, layers};
}

function affine({weights,bias,inputSize}, input, offset = 0) {
  const output = new Float32Array(bias.length);
  for (let row = 0; row < bias.length; row++) {
    let value = bias[row];
    for (let j = 0; j < inputSize; j++) value += weights[row * inputSize + j] * input[offset + j];
    output[row] = value;
  }
  return output;
}

function mlpLogits(layers, input) {
  for (const [index, layer] of layers.entries()) {
    input = affine(layer, input);
    if (index < layers.length - 1) input = input.map(value => Math.max(0, value));
  }
  return input;
}

function gruLogits({inputGates,recurrentGates,output}, input) {
  const size = recurrentGates.inputSize;
  const state = new Float32Array(size);
  const pooled = new Float32Array(size * 2);
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  for (let frame = 0; frame < FRAME_COUNT; frame++) {
    const fromInput = affine(inputGates, input, frame * FEATURE_COUNT);
    const fromState = affine(recurrentGates, state);
    // PyTorch stores the reset, update, and candidate gates in that order.
    for (let i = 0; i < size; i++) {
      const reset = sigmoid(fromInput[i] + fromState[i]);
      const update = sigmoid(fromInput[i + size] + fromState[i + size]);
      const candidate = Math.tanh(fromInput[i + 2 * size] + reset * fromState[i + 2 * size]);
      state[i] = (1 - update) * candidate + update * state[i];
      pooled[i] += state[i] / FRAME_COUNT;
    }
  }
  pooled.set(state, size);
  return affine(output, pooled);
}

export function predictGesture(model, features) {
  const input = model.recurrent ? gruLogits(model.recurrent, features) : mlpLogits(model.layers, features);
  let winner = 0;
  for (let i = 1; i < input.length; i++) if (input[i] > input[winner]) winner = i;
  const sum = input.reduce((total, logit) => total + Math.exp(logit - input[winner]), 0);
  return {label:model.labels[winner], score:1 / sum};
}

export function createGestureRecognizer(model) {
  const frames = [];
  let lastPrediction = -Infinity;
  let candidate = null;
  let lastAction = -Infinity;
  let neutralFrames = 0;
  let latched = false;
  const reset = () => {
    frames.length = 0;
    candidate = null;
    lastPrediction = -Infinity;
    lastAction = -Infinity;
    neutralFrames = 0;
    latched = false;
  };
  return {
    reset,
    update(points, now, canAct, exitThreshold = .85) {
      if (!points) {
        // A short occlusion keeps the gesture history. A long one requires a fresh window.
        if (frames.length && now - frames.at(-1).t > MAX_GAP_MS) reset();
        return null;
      }
      if (frames.length && now - frames.at(-1).t > MAX_GAP_MS) reset();
      if (frames.length && now <= frames.at(-1).t) return null;
      frames.push({t:now, points});
      while (frames.length >= 2 && frames[1].t <= now - WINDOW_MS) frames.shift();
      if (now - lastPrediction < PREDICTION_INTERVAL_MS) return null;
      const features = gestureFeatures(frames, now);
      if (!features) return null;
      lastPrediction = now;
      const {label, score} = predictGesture(model, features);
      const threshold = label === 'clear' ? .95 : label === 'exit_preview' ? exitThreshold : .85;
      if (label === 'background' || score < threshold) {
        candidate = null;
        neutralFrames++;
        if (neutralFrames >= 3) latched = false;
        return null;
      }
      neutralFrames = 0;
      if (!canAct(label) || now - lastAction < 1000 || latched) {
        candidate = null;
        return null;
      }
      if (candidate !== label) {
        candidate = label;
        return null;
      }
      candidate = null;
      latched = true;
      lastAction = now;
      return {label, score};
    }
  };
}
