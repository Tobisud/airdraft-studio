const PINCH_START = .18;
const PINCH_RELEASE = .25;
const PINCH_HOLD_MS = 100;
const ORBIT_DEAD_ZONE = .012;
const ZOOM_MIN_GAP = .28;
const ZOOM_DEAD_ZONE = .04;
const ZOOM_CONFIRM_MS = 95;
const ZOOM_SETTLE_MS = 120;
const FAST_GAP_PER_SECOND = 1.9;
const SWEEP_SETTLE_MS = 320;

export function isClosedFist(hand, aspect) {
  // Project the fingertips along the wrist-to-knuckle axis in palm lengths.
  // An ordinary pinch can curl the outer fingers, but its index stays ahead.
  const wrist = hand[0];
  const middle = hand[9];
  const x = (middle.x - wrist.x) * aspect;
  const y = middle.y - wrist.y;
  const z = (middle.z - wrist.z) * aspect;
  const lengthSquared = x*x + y*y + z*z;
  const reach = base => {
    const knuckle = hand[base];
    const tip = hand[base + 3];
    return ((tip.x-knuckle.x)*aspect*x + (tip.y-knuckle.y)*y + (tip.z-knuckle.z)*aspect*z)
      / lengthSquared;
  };
  return reach(5) < .05 && [9,13,17].filter(base => reach(base) < .10).length >= 2;
}

export function previewHandSample(hand, aspect, palm, gap, closedFist) {
  const distance = (a,b) => Math.hypot((a.x-b.x)*aspect,a.y-b.y,(a.z-b.z)*aspect);
  let extended = 0;
  for (const base of [5,9,13,17]) {
    const [knuckle,first,second,tip] = hand.slice(base, base + 4);
    const length = distance(knuckle,first) + distance(first,second) + distance(second,tip);
    if (length > 0 && distance(knuckle,tip) >= .82 * length) extended++;
  }
  return {
    x:1 - (hand[0].x + hand[5].x + hand[9].x + hand[17].x) / 4,
    y:(hand[0].y + hand[5].y + hand[9].y + hand[17].y) / 4,
    aspect, palm, gap, closedFist, openPalm:extended >= 3
  };
}

export function createPreviewGestures(move, setStatus) {
  let armed;
  let previous;
  let pinchSince;
  let grip;
  let zoom;
  let zoomBlockedUntil;
  let sweepBlockedUntil;

  function reset() {
    armed = false;
    previous = null;
    pinchSince = null;
    grip = null;
    zoom = null;
    zoomBlockedUntil = 0;
    sweepBlockedUntil = 0;
  }

  function blockZoom(now) {
    zoom = null;
    zoomBlockedUntil = now + ZOOM_SETTLE_MS;
  }

  function orbit(hand, elapsed) {
    if (!grip) {
      grip = {x:hand.x,y:hand.y,filteredX:hand.x,filteredY:hand.y};
      return;
    }
    const smoothing = 1 - Math.exp(-elapsed / 65);
    grip.filteredX += smoothing * (hand.x - grip.filteredX);
    grip.filteredY += smoothing * (hand.y - grip.filteredY);
    const dx = grip.filteredX - grip.x;
    const dy = grip.filteredY - grip.y;
    const distance = Math.hypot(dx, dy);
    if (distance <= ORBIT_DEAD_ZONE) return;
    const fraction = 1 - ORBIT_DEAD_ZONE / distance;
    grip.x += dx * fraction;
    grip.y += dy * fraction;
    move(-2 * Math.PI * dx * fraction, -Math.PI * dy * fraction, 1);
  }

  function adjustZoom(gap, elapsed, now) {
    zoom ??= {anchor:gap,filtered:gap,direction:0,since:now};
    const smoothing = 1 - Math.exp(-elapsed / 55);
    zoom.filtered += smoothing * (gap - zoom.filtered);
    const spread = zoom.filtered - zoom.anchor;
    const direction = Math.abs(spread) > ZOOM_DEAD_ZONE ? Math.sign(spread) : 0;
    if (direction !== zoom.direction) {
      zoom.direction = direction;
      zoom.since = now;
    }
    if (!direction || now - zoom.since < ZOOM_CONFIRM_MS) {
      setStatus('Move thumb and index slowly to zoom');
      return;
    }
    const change = spread - direction * ZOOM_DEAD_ZONE;
    zoom.anchor += change;
    move(0, 0, Math.exp(1.8 * change));
    setStatus(direction > 0 ? 'Zooming out' : 'Zooming in');
  }

  reset();
  return {
    reset,
    update(hand, now) {
      if (!hand || !Number.isFinite(hand.gap)) {
        reset();
        setStatus('Show your hand');
        return;
      }
      if (hand.closedFist) {
        reset();
        blockZoom(now);
        setStatus('Open thumb and index to control the model');
        return;
      }

      if (previous && now - previous.time > 220) reset();
      const elapsed = previous ? Math.max(0, now - previous.time) : 0;
      const {gap} = hand;
      // Reject fast changes before smoothing so a snap cannot become a slow zoom.
      const speedLimit = Math.max(.045, FAST_GAP_PER_SECOND * elapsed / 1000);
      if (previous && Math.abs(gap - previous.gap) > speedLimit) blockZoom(now);
      if (previous && hand.openPalm && gap >= ZOOM_MIN_GAP) {
        const dx = Math.abs(hand.x - previous.x) * hand.aspect;
        const dy = Math.abs(hand.y - previous.y);
        // Allow diagonal sweeps and measure travel in palm lengths to account for camera distance.
        if (dx > Math.max(dy * .65, hand.palm * Math.max(.022, .65 * elapsed / 1000))) {
          sweepBlockedUntil = now + SWEEP_SETTLE_MS;
        }
      }
      previous = {gap,x:hand.x,y:hand.y,time:now};

      const pinching = gap < (pinchSince === null ? PINCH_START : PINCH_RELEASE);
      if (pinching) {
        zoom = null;
        if (armed) {
          pinchSince ??= now;
          if (now - pinchSince >= PINCH_HOLD_MS) {
            orbit(hand, elapsed);
            setStatus('Orbit mode');
            return;
          }
        }
        setStatus(armed ? 'Hold pinch to orbit' : 'Open thumb and index, then pinch to orbit');
        return;
      }

      if (pinchSince !== null) blockZoom(now);
      pinchSince = null;
      grip = null;
      if (gap >= ZOOM_MIN_GAP) armed = true;
      if (now < sweepBlockedUntil) {
        zoom = null;
        setStatus('Zoom paused during hand sweep');
        return;
      }
      if (gap < ZOOM_MIN_GAP || now < zoomBlockedUntil) {
        zoom = null;
        setStatus('Move thumb and index slowly to zoom');
        return;
      }
      adjustZoom(gap, elapsed, now);
    }
  };
}
