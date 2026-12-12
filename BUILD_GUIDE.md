# Build Neural Pong From Scratch — Complete Step-by-Step Guide

This guide walks you through building **Neural Pong** completely on your own in a single `index.html` file—with **zero external libraries**. Every step ends with a **Test Checkpoint** so you can open the file in your browser and see your progress come alive piece by piece.

> **Clone mode (new):** the shipped game now defaults to an imitation-learning AI. A third
> net (`cloneNet`, `5 → 20 → 20 → 1`) is pretrained on a competent "return the ball" prior,
> then continuously behavior-clones where *you* position your paddle. The AI side uses the
> same side-agnostic features (`arrival y`, `ball y`, `approaching`, `distance`, `speed`), so
> it can play your mirror image. Use the **Mode: Clone/Beat** button to switch between the
> clone and the adversarial AI described in the rest of this guide.

---

## How the Whole Game Fits Together

```mermaid
flowchart LR
  Input["Player Input (Keys / Mouse / Touch)"] --> Loop["60 FPS Physics Step"]
  Loop --> Bounce["Wall & Paddle Bounces"]
  Bounce --> Train["Online Backprop + Adam"]
  Train --> StyleNet["Style Net (4-16-16-1)"]
  Train --> InterNet["Interceptor Net (5-24-24-1)"]
  StyleNet --> Aim["Counter-Aiming (20 Angles)"]
  InterNet --> Aim
  Aim --> AIPaddle["AI Paddle Movement"]
  AIPaddle --> Loop
  Train --> Storage["Browser localStorage"]
```

> [!TIP]
> Create a brand-new folder (for example, `my-neural-pong`) and create one empty file inside it called `index.html`. Open `index.html` in both your code editor and your web browser.

---

## Step 1: HTML Page, Controls Bar & Mobile-Ready Styling

First, build the page layout:
- A `<canvas>` (`800 × 500` logical pixels) with `touch-action: none` so dragging on a phone moves your paddle instead of scrolling the page.
- A status bar with an **AI mastery progress bar**, **status message**, **paddle speed slider**, **Start/Pause button**, and **Reset AI memory button**.

Paste this into your empty `index.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Neural Pong</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: #0b0f19;
    color: #d8e1f0;
    font-family: ui-monospace, Menlo, monospace;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 12px;
  }
  canvas {
    touch-action: none;
    height: auto;
    width: 100%;
    max-width: 800px;
    -webkit-user-select: none;
    user-select: none;
    background: #05070d;
    border: 2px solid #2a3550;
    border-radius: 8px;
  }
  .row {
    display: flex;
    gap: 16px;
    margin-top: 10px;
    align-items: center;
    flex-wrap: wrap;
    justify-content: center;
  }
  .bar {
    width: 200px;
    height: 10px;
    background: #1b2338;
    border-radius: 5px;
    overflow: hidden;
  }
  .bar > div {
    height: 100%;
    background: linear-gradient(90deg, #3b82f6, #22d3ee);
    width: 0;
  }
  button {
    background: #1b2338;
    color: #d8e1f0;
    border: 1px solid #2a3550;
    padding: 10px 16px;
    border-radius: 6px;
    cursor: pointer;
    font: inherit;
  }
  small {
    opacity: 0.7;
    margin-top: 8px;
    text-align: center;
  }
</style>
</head>
<body>
  <h2 style="margin:0 0 8px">Neural Pong</h2>
  <canvas id="c" width="800" height="500"></canvas>

  <div class="row">
    <div>
      AI mastery: <span id="skillTxt">0%</span>
      <div class="bar"><div id="skill"></div></div>
    </div>
    <div id="status">Press SPACE or tap Start</div>
    <div>
      Your speed: <b id="spdTxt"></b><br>
      <input type="range" id="spd" min="3" max="24" step="1">
    </div>
    <button id="startBtn">Start</button>
    <button id="reset">Reset AI memory</button>
  </div>

  <small>Move: W/S, ↑/↓ or mouse &nbsp;|&nbsp; SPACE: start/pause &nbsp;|&nbsp; [ / ]: slower / faster paddle</small>

  <script>
    // All game and neural network code goes inside here in Steps 2–6!
  </script>
</body>
</html>
```

**Test Checkpoint 1:** Open `index.html` in your browser. You should see the dark court box, mastery bar, slider, and buttons.

---

## Step 2: Build the Neural Network Class From Scratch

Before writing Pong physics, let's build the brain (`class Net`) at the very top of `<script>`.

### What you are coding and why
1. **Constructor (`sizes`):** Takes an array of layer widths like `[4, 16, 16, 1]`. Initializes weights `W` with Xavier/Glorot scaling so signals neither vanish nor explode, biases `B` at zero, and Adam momentum buffers (`mW`, `vW`, `mB`, `vB`).
2. **Forward pass (`forward(x)`):** Multiplies inputs by weights, adds biases, and applies $\tanh(z)$ on hidden layers (squashing activations to $[-1, 1]$) while keeping the final output layer linear.
3. **Training (`train(x, y, lr)`):**
   - Computes prediction error $d = \hat{y} - y$ (the gradient of Mean Squared Error $\frac{1}{2}(\hat{y}-y)^2$).
   - Propagates gradients backward layer by layer using the derivative of $\tanh$: $1 - a^2$.
   - Updates every weight and bias using the **Adam optimizer**, which keeps a running average of gradients and squared gradients for fast, stable online learning.

Put this at the top of `<script>`:

```javascript
// ===================== 1. Tiny Neural Network (MLP + Backprop + Adam) =====================
class Net {
  constructor(sizes) {
    this.s = sizes;
    this.W = []; this.B = [];
    this.mW = []; this.vW = [];
    this.mB = []; this.vB = [];
    this.t = 0;

    for (let l = 0; l < sizes.length - 1; l++) {
      const n = sizes[l], m = sizes[l + 1];
      const sc = Math.sqrt(2 / (n + m));
      this.W.push(Float64Array.from({ length: n * m }, () => (Math.random() * 2 - 1) * sc * 1.7));
      this.B.push(new Float64Array(m));
      this.mW.push(new Float64Array(n * m));
      this.vW.push(new Float64Array(n * m));
      this.mB.push(new Float64Array(m));
      this.vB.push(new Float64Array(m));
    }
  }

  forward(x) {
    const acts = [Float64Array.from(x)];
    for (let l = 0; l < this.W.length; l++) {
      const n = this.s[l], m = this.s[l + 1];
      const a = acts[l], o = new Float64Array(m);
      const isLast = l === this.W.length - 1;
      for (let j = 0; j < m; j++) {
        let z = this.B[l][j];
        for (let i = 0; i < n; i++) z += a[i] * this.W[l][i * m + j];
        o[j] = isLast ? z : Math.tanh(z);
      }
      acts.push(o);
    }
    return acts;
  }

  predict(x) {
    const a = this.forward(x);
    return a[a.length - 1];
  }

  train(x, y, lr = 0.003) {
    const acts = this.forward(x), L = this.W.length;
    let d = acts[L].map((v, i) => v - y[i]); // MSE gradient
    this.t++;
    const b1 = 0.9, b2 = 0.999;

    for (let l = L - 1; l >= 0; l--) {
      const n = this.s[l], m = this.s[l + 1], a = acts[l];
      const nd = new Float64Array(n);

      // Propagate error gradient to previous layer
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < m; j++) nd[i] += d[j] * this.W[l][i * m + j];
      }

      // Adam update for weights
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < m; j++) {
          const k = i * m + j, g = d[j] * a[i];
          this.mW[l][k] = b1 * this.mW[l][k] + (1 - b1) * g;
          this.vW[l][k] = b2 * this.vW[l][k] + (1 - b2) * g * g;
          const mHat = this.mW[l][k] / (1 - b1 ** this.t);
          const vHat = this.vW[l][k] / (1 - b2 ** this.t);
          this.W[l][k] -= lr * mHat / (Math.sqrt(vHat) + 1e-8);
        }
      }

      // Adam update for biases
      for (let j = 0; j < m; j++) {
        this.mB[l][j] = b1 * this.mB[l][j] + (1 - b1) * d[j];
        this.vB[l][j] = b2 * this.vB[l][j] + (1 - b2) * d[j] * d[j];
        const mHat = this.mB[l][j] / (1 - b1 ** this.t);
        const vHat = this.vB[l][j] / (1 - b2 ** this.t);
        this.B[l][j] -= lr * mHat / (Math.sqrt(vHat) + 1e-8);
      }

      // Apply tanh derivative (1 - tanh^2) for hidden layers
      if (l > 0) d = nd.map((v, i) => v * (1 - acts[l][i] ** 2));
    }
  }

  toJSON() {
    return { s: this.s, W: this.W.map(a => Array.from(a)), B: this.B.map(a => Array.from(a)) };
  }

  load(o) {
    if (JSON.stringify(o.s) !== JSON.stringify(this.s)) return false;
    this.W = o.W.map(a => Float64Array.from(a));
    this.B = o.B.map(a => Float64Array.from(a));
    return true;
  }
}
```

**Test Checkpoint 2:** Open the browser DevTools Console (`Cmd+Option+J` on Mac or `F12`) and run:
`const n = new Net([2, 4, 1]); n.predict([0.5, -0.5]);` — you should see a `Float64Array(1)` prediction!

---

## Step 3: Constants, Bounce Math & Pre-Training the Two Networks

Now create the game constants, the wall-bounce geometry helper, and the **two neural networks**:
1. **`interceptor` (`5 → 24 → 24 → 1`):** Learns subtle residual corrections on top of the geometric wall-bounce arrival point `landing()`.
2. **`styleNet` (`4 → 16 → 16 → 1`):** Starts with a sensible prior (*"the player stays near their current Y position"*) and then learns your real movement habits during play.

Add this right below `class Net`:

```javascript
// ===================== 2. Constants & Neural Networks =====================
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const W = 800, H = 500;          // Court dimensions
const PW = 12, PH = 90, R = 8;   // Paddle width, paddle height, ball radius
const AIX = 30, PLX = W - 30;    // X-positions of AI and Player paddles
const BASE = 6, MAXS = 24;       // Starting ball speed & max speed cap
const GROW = 1.08, ANG = 1.2;    // 8% speed boost per hit & max bounce angle (radians)

// Player speed defaults to 12 px/frame; AI tops out at 10 px/frame (2 + 8)
let PLAYER_V = +(localStorage.getItem('pongPlayerV') || 12);
const AI_BASE_V = 2, AI_GAIN_V = 8;
const LS = 'neuralPongV2';

const interceptor = new Net([5, 24, 24, 1]);
const styleNet = new Net([4, 16, 16, 1]);
let hitsObserved = 0, styleSamples = 0, interceptSamples = 0;

// Reflects an unfolded Y coordinate back into [R, H - R] to handle top/bottom wall bounces
function fold(y) {
  const lo = R, hi = H - R, span = hi - lo;
  let v = (y - lo) % (2 * span);
  if (v < 0) v += 2 * span;
  return lo + (v > span ? 2 * span - v : v);
}

// Exact geometric Y where ball at (bx, by) with velocity (vx, vy) crosses target x
function landing(bx, by, vx, vy, x) {
  const t = (x - bx) / vx;
  return fold(by + vy * t);
}

function feat1(bx, by, vx, vy) {
  return [bx / W, by / H, vx / MAXS, vy / MAXS, 0];
}

function estimate(bx, by, vx, vy) {
  const base = landing(bx, by, vx, vy, AIX + PW + R);
  const residual = interceptor.predict(feat1(bx, by, vx, vy))[0] * H;
  return { base, y: Math.max(R, Math.min(H - R, base + residual)) };
}

function pretrain() {
  // Start interceptor near 0 residual correction
  for (let i = 0; i < 1500; i++) {
    const bx = 60 + Math.random() * 680, by = R + Math.random() * (H - 2 * R);
    interceptor.train(feat1(bx, by, -8, 3), [0], 0.004);
  }
  // Start styleNet with the baseline assumption: player stays near current player.y (py)
  for (let i = 0; i < 4000; i++) {
    const ly = Math.random(), py = Math.random(), sp = Math.random();
    styleNet.train([ly, py, sp, 0], [py], 0.005);
  }
}

function loadMemory() {
  try {
    const o = JSON.parse(localStorage.getItem(LS) || 'null');
    if (o && styleNet.load(o.style) && interceptor.load(o.inter)) {
      hitsObserved = o.hits; styleSamples = o.ss; interceptSamples = o.is;
      return true;
    }
  } catch (e) {}
  return false;
}

function saveMemory() {
  try {
    localStorage.setItem(LS, JSON.stringify({
      style: styleNet.toJSON(),
      inter: interceptor.toJSON(),
      hits: hitsObserved,
      ss: styleSamples,
      is: interceptSamples
    }));
  } catch (e) {}
}

if (!loadMemory()) pretrain();
```

---

## Step 4: Game State & AI Counter-Aiming Brain

Here is where the AI uses `styleNet` to outsmart a faster human paddle:
- `skill()` climbs from `0` to `1` (`100%`) over the first **40 returns** it studies from you.
- Once `skill() >= 0.35`, `chooseAim(arrY)` tests **20 different hit positions** across the AI's paddle (`-0.95` to `+0.95`). For each resulting shot trajectory, it asks `styleNet` where *you* will end up standing, and picks the angle that lands **farthest away from your predicted position**.
- To strike the ball at that chosen offset, the AI shifts its target paddle center by `-aimOffset * (PH / 2) * 0.9`.

Add this below Step 3:

```javascript
// ===================== 3. Game State & AI Decision Logic =====================
let ball, player, ai, score = { ai: 0, you: 0 }, running = false, rally = 0;
let keys = {}, mouseY = null;
let trainBuf = [];   // Interceptor samples collected while ball approaches AI
let styleRec = null; // Pending situation recorded when AI hits ball toward you
let aimOffset = 0;

function skill() {
  return Math.min(1, hitsObserved / 40);
}

function resetBall(dir) {
  const a = (Math.random() * 2 - 1) * 0.5;
  const sp = BASE * (1 + 0.8 * skill());
  ball = { x: W / 2, y: H / 2, vx: dir * sp * Math.cos(a), vy: sp * Math.sin(a), sp };
  trainBuf = [];
  styleRec = null;
  rally = 0;
}

player = { y: H / 2 };
ai = { y: H / 2 };
resetBall(1);

function chooseAim(arrY) {
  const sp = Math.min(MAXS, ball.sp * GROW);
  let best = 0, bestScore = -1;

  for (let off = -0.95; off <= 0.951; off += 0.1) {
    const ang = off * ANG;
    const vx = sp * Math.cos(ang), vy = sp * Math.sin(ang);
    const ly = landing(AIX + PW, arrY, vx, vy, PLX - PW);
    const predPlayerY = styleNet.predict([ly / H, player.y / H, sp / MAXS, 0])[0] * H;

    // Maximize gap between ball landing spot and predicted player paddle, with slight safety margin
    const reach = Math.abs(ly - predPlayerY) - 0.3 * Math.abs(off) * PH;
    if (reach > bestScore) {
      bestScore = reach;
      best = off;
    }
  }
  return best;
}

function aiUpdate() {
  const sk = skill();
  let target = H / 2;

  if (ball.vx < 0) {
    const predY = estimate(ball.x, ball.y, ball.vx, ball.vy).y;
    aimOffset = sk >= 0.35 ? chooseAim(predY) : 0;
    target = predY - aimOffset * (PH / 2) * 0.9;
    // Early-game wobble that disappears as mastery approaches 100%
    target += (Math.sin(performance.now() / 300) * 45) * (1 - sk);
  }

  const maxV = (AI_BASE_V + AI_GAIN_V * sk) * (ball.vx < 0 ? 1 : 0.6);
  const d = target - ai.y;
  ai.y += Math.max(-maxV, Math.min(maxV, d));
  ai.y = Math.max(PH / 2, Math.min(H - PH / 2, ai.y));
}
```

---

## Step 5: Physics Step, Online Learning Triggers & Rendering

Now connect movement, collisions, live training, and drawing:
- **When the AI hits (or misses) a ball:** `learnArrival(ball.y)` trains `interceptor` on the actual arrival coordinate, and records `styleRec = [landingY / H, player.y / H, ball.sp / MAXS, 0]`.
- **When the ball reaches your side (hit or miss):** `styleNet.train(styleRec, [player.y / H], 0.01)` trains the player-style network on where your paddle *actually* moved!

Add this below Step 4:

```javascript
// ===================== 4. Physics Step, Live Training & Drawing =====================
function playerUpdate() {
  const v = PLAYER_V;
  if (keys['w'] || keys['arrowup']) { player.y -= v; mouseY = null; }
  if (keys['s'] || keys['arrowdown']) { player.y += v; mouseY = null; }
  if (mouseY !== null) player.y += Math.max(-PLAYER_V, Math.min(PLAYER_V, mouseY - player.y));
  player.y = Math.max(PH / 2, Math.min(H - PH / 2, player.y));
}

function bounce(p, isAI) {
  const off = Math.max(-1, Math.min(1, (ball.y - p.y) / (PH / 2)));
  ball.sp = Math.min(MAXS, ball.sp * GROW);
  const ang = off * ANG;
  ball.vx = (isAI ? 1 : -1) * ball.sp * Math.cos(ang);
  ball.vy = ball.sp * Math.sin(ang);
  rally++;
}

function learnArrival(actualY) {
  for (const t of trainBuf) {
    interceptor.train(t.f, [(actualY - t.base) / H], 0.002);
    interceptSamples++;
  }
  trainBuf = [];
}

function step() {
  playerUpdate();
  aiUpdate();

  ball.x += ball.vx;
  ball.y += ball.vy;

  // Top & bottom wall collisions
  if (ball.y < R) { ball.y = R; ball.vy *= -1; }
  if (ball.y > H - R) { ball.y = H - R; ball.vy *= -1; }

  // Sample trajectory frames while ball heads toward AI
  if (ball.vx < 0 && Math.random() < 0.15) {
    trainBuf.push({
      f: feat1(ball.x, ball.y, ball.vx, ball.vy),
      base: landing(ball.x, ball.y, ball.vx, ball.vy, AIX + PW + R)
    });
  }

  // AI paddle collision
  if (ball.vx < 0 && ball.x - R <= AIX + PW && ball.x > AIX - 10) {
    if (Math.abs(ball.y - ai.y) <= PH / 2 + R) {
      learnArrival(ball.y);
      ball.x = AIX + PW + R;
      bounce(ai, true);
      const ly = landing(ball.x, ball.y, ball.vx, ball.vy, PLX - PW);
      styleRec = [ly / H, player.y / H, ball.sp / MAXS, 0];
    }
  }

  // Player paddle collision
  if (ball.vx > 0 && ball.x + R >= PLX && ball.x < PLX + PW) {
    if (Math.abs(ball.y - player.y) <= PH / 2 + R) {
      if (styleRec) { styleNet.train(styleRec, [player.y / H], 0.01); styleSamples++; }
      styleRec = null;
      hitsObserved++;
      ball.x = PLX - R;
      bounce(player, false);
      saveMemory();
    }
  }

  // Scoring (left & right walls)
  if (ball.x < -R) {
    learnArrival(ball.y);
    score.you++;
    resetBall(-1);
    ball.vx = Math.abs(ball.vx);
    running = true;
  } else if (ball.x > W + R) {
    score.ai++;
    if (styleRec) {
      styleNet.train(styleRec, [player.y / H], 0.01);
      styleSamples++;
      styleRec = null;
    }
    resetBall(1);
    ball.vx = -Math.abs(ball.vx);
  }
}

function draw() {
  ctx.clearRect(0, 0, W, H);

  // Center net
  ctx.strokeStyle = '#1b2338';
  ctx.setLineDash([8, 10]);
  ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();
  ctx.setLineDash([]);

  // Paddles & ball
  ctx.fillStyle = '#22d3ee'; ctx.fillRect(AIX, ai.y - PH / 2, PW, PH);
  ctx.fillStyle = '#f8fafc'; ctx.fillRect(PLX, player.y - PH / 2, PW, PH);
  ctx.beginPath(); ctx.arc(ball.x, ball.y, R, 0, Math.PI * 2);
  ctx.fillStyle = '#fbbf24'; ctx.fill();

  // Scoreboard & labels
  ctx.font = '40px ui-monospace,Menlo,monospace';
  ctx.fillStyle = '#3b4a6b'; ctx.textAlign = 'center';
  ctx.fillText(score.ai, W / 2 - 60, 55);
  ctx.fillText(score.you, W / 2 + 60, 55);

  ctx.font = '12px ui-monospace,Menlo,monospace';
  ctx.fillStyle = '#6b7da3';
  ctx.fillText('AI', AIX + 6, H - 10);
  ctx.fillText('YOU', PLX - 4, H - 10);

  // Paused overlay
  if (!running) {
    ctx.fillStyle = 'rgba(5,7,13,0.55)';
    ctx.fillRect(0, 0, W, H);
    ctx.font = 'bold 24px ui-monospace,Menlo,monospace';
    ctx.fillStyle = '#d8e1f0';
    ctx.fillText('Tap game or press SPACE to play', W / 2, H / 2);
  }

  // DOM HUD updates
  const s = skill();
  document.getElementById('skill').style.width = (s * 100) + '%';
  document.getElementById('skillTxt').textContent =
    Math.round(s * 100) + '% (' + hitsObserved + ' of your returns studied)';
  document.getElementById('status').textContent = !running
    ? 'Paused — press SPACE or tap Start'
    : s < 0.35
      ? 'AI is watching how you play…'
      : s < 1
        ? 'AI is adapting to your style…'
        : 'AI has mastered you. Good luck.';
}
```

---

## Step 6: Fixed-Timestep Loop & Desktop + Phone Controls

Finally, wire up the 60 FPS fixed-timestep game loop (`16.67 ms` per physics step so the game plays at the exact same speed on 60 Hz, 120 Hz, and mobile screens) along with keyboard, mouse, slider, and touch listeners.

Add this right below Step 5 (just before `</script>`):

```javascript
// ===================== 5. Main Loop & Input Listeners =====================
let last = 0, acc = 0;
function loop(t) {
  acc += Math.min(50, t - last);
  last = t;
  while (acc >= 16.67) {
    if (running) step();
    acc -= 16.67;
  }
  draw();
  requestAnimationFrame(loop);
}

function toggle() {
  running = !running;
  document.getElementById('startBtn').textContent = running ? 'Pause' : 'Start';
}

// Keyboard controls
addEventListener('keydown', e => {
  const k = e.key.toLowerCase();
  keys[k] = true;
  if (k === ' ') { toggle(); e.preventDefault(); }
  if (k.startsWith('arrow')) e.preventDefault();
  if (e.key === '[' || e.key === ']') {
    PLAYER_V = Math.max(3, Math.min(24, PLAYER_V + (e.key === ']' ? 1 : -1)));
    spd.value = PLAYER_V;
    spdTxt.textContent = PLAYER_V;
    localStorage.setItem('pongPlayerV', PLAYER_V);
  }
});
addEventListener('keyup', e => keys[e.key.toLowerCase()] = false);

// Mouse controls
cv.addEventListener('mousemove', e => {
  const r = cv.getBoundingClientRect();
  mouseY = (e.clientY - r.top) * H / r.height;
});

// Touch controls (mobile phones & tablets)
function touchY(e) {
  const r = cv.getBoundingClientRect();
  const t = e.touches[0];
  mouseY = (t.clientY - r.top) * H / r.height;
}
cv.addEventListener('touchstart', e => {
  e.preventDefault();
  touchY(e);
  if (!running) toggle();
}, { passive: false });
cv.addEventListener('touchmove', e => {
  e.preventDefault();
  touchY(e);
}, { passive: false });

if ('ontouchstart' in window) {
  document.querySelector('small').innerHTML =
    'Touch &amp; drag on the game to move your paddle. Tap Start (or the game) to begin.';
}

// UI Buttons & Speed Slider
document.getElementById('startBtn').onclick = e => { toggle(); e.target.blur(); };
document.getElementById('reset').onclick = () => { localStorage.removeItem(LS); location.reload(); };

const spd = document.getElementById('spd'), spdTxt = document.getElementById('spdTxt');
spd.value = PLAYER_V;
spdTxt.textContent = PLAYER_V;
spd.oninput = () => {
  PLAYER_V = +spd.value;
  spdTxt.textContent = PLAYER_V;
  localStorage.setItem('pongPlayerV', PLAYER_V);
  spd.blur();
};

requestAnimationFrame(loop);
```

**Test Checkpoint 3 (Full Game!):** Reload `index.html`.
- Press **Space** or tap the court to start.
- Play ~15 returns and watch the status change from *"AI is watching how you play…"* to *"AI is adapting to your style…"*.
- Refresh the browser page—notice the mastery percentage stays saved from `localStorage`!

---

## Step 7: Deploy Your Game Online (GitHub → Vercel)

Once your `index.html` works locally, publish it so anyone can play on desktop or phone:

1. **Push to GitHub:**
   ```bash
   git init -b main
   git add index.html
   git commit -m "Build Neural Pong from scratch"
   gh repo create my-neural-pong --public --source=. --remote=origin --push
   ```
2. **Connect to Vercel:**
   - Go to [vercel.com/new](https://vercel.com/new) and sign in with GitHub.
   - Click **Import** next to `my-neural-pong` and click **Deploy** (no build command or framework config needed).
   - Every future `git push` automatically updates your live game URL in ~20 seconds.

---

## Ideas to Experiment With on Your Own

| Parameter / Function | Where in Code | What Happens When You Change It |
| :--- | :--- | :--- |
| `hitsObserved / 40` | `skill()` | Lower `40` to `20` to make the AI reach full mastery twice as fast. |
| `GROW = 1.08` | Constants | Increase to `1.12` for intense high-speed rallies. |
| `[4, 16, 16, 1]` | `styleNet` | Add a velocity input (how fast your paddle is currently moving) as the 4th feature instead of `0`! |
| `AI_GAIN_V = 8` | Constants | Lower to `5` to see how hard the AI can win purely on prediction when even slower. |
