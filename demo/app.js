// Lip Reader demo: everything runs in the browser.
// Test clips: sprite sheets of the exact model input. Webcam: MediaPipe finds the mouth, the crop matches GRID's
// framing, then the ONNX model reads it and a grammar-constrained CTC decoder picks the sentence.
import * as ort from './vendor/ort/ort.wasm.min.mjs';

const T = 75, H = 48, W = 96, COLS = 15;
const VOCAB = ['_', ' ', ...'abcdefghijklmnopqrstuvwxyz'];
const ID = Object.fromEntries(VOCAB.map((c, i) => [c, i]));
const SLOTS = [
  ['bin', 'lay', 'place', 'set'],
  ['blue', 'green', 'red', 'white'],
  ['at', 'by', 'in', 'with'],
  [...'abcdefghijklmnopqrstuvxyz'],
  ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'],
  ['again', 'now', 'please', 'soon'],
];
const SLOT_NAMES = ['Command', 'Colour', 'Preposition', 'Letter', 'Digit', 'Adverb'];
// GRID crop geometry, measured on the dataset: lip corners span 40% of the crop width, lips centred at 55% height
const MOUTH_FRAC = 0.40, CENTRE_Y = 0.55;
// grayscale statistics of the training crops (training/vsr_model.py)
const DATA_MEAN = 0.554, DATA_STD = 0.108;

const $ = (s) => document.querySelector(s);
const view = $('#view'), vctx = view.getContext('2d');
const strip = $('#strip'), sctx = strip.getContext('2d');
let session = null, playing = 0, mode = 'clips';

// ---------- model ----------
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
const modelReady = ort.InferenceSession.create('model/lipreader.onnx', { executionProviders: ['wasm'] })
  .then((s) => { session = s; $('#load').hidden = true; })
  .catch((e) => { $('#load').textContent = 'The model did not load: ' + e.message; throw e; });

async function readLips(frames) {
  await modelReady;
  const t0 = performance.now();
  const out = await session.run({ frames: new ort.Tensor('float32', frames, [1, 1, T, H, W]) });
  const ms = performance.now() - t0;
  const lp = out.log_probs.data; // (T, 1, V)
  return { greedy: greedy(lp), grammar: grammarDecode(lp), ms };
}

function greedy(lp) {
  const V = VOCAB.length; let prev = 0, s = '';
  for (let t = 0; t < T; t++) {
    let k = 0;
    for (let v = 1; v < V; v++) if (lp[t * V + v] > lp[t * V + k]) k = v;
    if (k !== prev && k !== 0) s += VOCAB[k];
    prev = k;
  }
  return s.split(' ').filter(Boolean).join(' ');
}

// Viterbi over the CTC graph of every sentence the GRID grammar allows (same algorithm as training/grammar.py)
const GRAPH = (() => {
  const nodes = []; let prevEnds = [-1];
  SLOTS.forEach((words, si) => {
    if (si) { nodes.push({ l: ID[' '], p: prevEnds, w: null }); prevEnds = [nodes.length - 1]; }
    const ends = [];
    words.forEach((w, wi) => {
      let p = prevEnds;
      for (const c of w) { nodes.push({ l: ID[c], p, w: [si, wi] }); p = [nodes.length - 1]; }
      ends.push(nodes.length - 1);
    });
    prevEnds = ends;
  });
  const n = nodes.length, S = 2 * n + 1, preds = [];
  nodes.forEach((nd, i) => {
    const b = [2 * i], l = [2 * i + 1, 2 * i];
    for (const p of nd.p) if (p >= 0) { b.push(2 * p + 1); if (nodes[p].l !== nd.l) l.push(2 * p + 1); }
    preds.push(b, l);
  });
  preds.push([2 * n, ...prevEnds.map((f) => 2 * f + 1)]);
  const starts = [];
  nodes.forEach((nd, i) => { if (nd.p.includes(-1)) starts.push(2 * i, 2 * i + 1); });
  return { nodes, n, S, preds, starts, finals: prevEnds };
})();

function grammarDecode(lp) {
  const { nodes, n, S, preds, starts, finals } = GRAPH, V = VOCAB.length, NEG = -1e30;
  const emit = (t, s) => (s % 2 === 0 ? lp[t * V] : lp[t * V + nodes[s >> 1].l]);
  let score = new Float64Array(S).fill(NEG);
  const back = new Int32Array(T * S);
  for (const s of starts) score[s] = emit(0, s);
  for (let t = 1; t < T; t++) {
    const next = new Float64Array(S).fill(NEG);
    for (let s = 0; s < S; s++) {
      let j = -1, best = NEG;
      for (const p of preds[s]) if (score[p] > best) { best = score[p]; j = p; }
      if (j < 0 || best <= NEG / 2) continue;
      next[s] = best + emit(t, s); back[t * S + s] = j;
    }
    score = next;
  }
  let s = 2 * n;
  for (const f of finals) if (score[2 * f + 1] > score[s]) s = 2 * f + 1;
  const words = [];
  for (let t = T - 1; t >= 0; t--) {
    if (s % 2 === 1 && s !== 2 * n && nodes[s >> 1].w) { const [si, wi] = nodes[s >> 1].w; words[si] = wi; }
    if (t) s = back[t * S + s];
  }
  return SLOTS.map((ws, si) => ws[words[si] ?? 0]).join(' ');
}

function wordErrors(ref, hyp) {
  const a = ref.split(' '), b = hyp.split(' ');
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1]));
    prev = cur;
  }
  return prev[b.length];
}

function markWords(el, ref, hyp) {
  el.replaceChildren();
  const r = ref ? ref.split(' ') : null;
  hyp.split(' ').forEach((w, i) => {
    const span = document.createElement('span');
    span.textContent = w;
    if (r && r.length === 6) span.className = r[i] === w ? 'good' : 'bad';
    el.append(span, ' ');
  });
}

function showResult(res, ref) {
  markWords($('#hyp-grammar'), ref, res.grammar);
  $('#hyp-greedy').textContent = res.greedy || '(nothing)';
  $('#m-ms').textContent = res.ms.toFixed(0) + ' ms';
  $('#m-wer').textContent = ref ? `${wordErrors(ref, res.grammar)} of 6` : '–';
}

// ---------- drawing ----------
function drawStrip(gray) { // 15 of the 75 frames, every 5th
  const img = sctx.createImageData(W * 15, H);
  for (let k = 0; k < 15; k++) {
    const f = k * 5;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const v = Math.max(0, Math.min(255, gray[f * H * W + y * W + x] * 255)), o = (y * W * 15 + k * W + x) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v; img.data[o + 3] = 255;
    }
  }
  strip.width = W * 15; strip.height = H;
  sctx.putImageData(img, 0, 0);
}

function play(frames) { // frames: array of 75 drawables (canvas or sprite cells)
  const id = ++playing; let i = 0, t0 = performance.now();
  $('#screen-msg').hidden = true;
  const step = (now) => {
    if (id !== playing) return;
    i = Math.floor((now - t0) / 40) % (T + 25); // 3 s of speech, 1 s pause
    frames(Math.min(i, T - 1));
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------- test clips ----------
const loadImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });

async function initClips() {
  const clips = await (await fetch('clips/clips.json')).json();
  const box = $('#clips');
  for (const c of clips) {
    const b = document.createElement('button');
    b.className = 'clip'; b.type = 'button'; b.setAttribute('aria-pressed', 'false');
    const cv = document.createElement('canvas'); cv.width = 160; cv.height = 80;
    const label = document.createElement('span');
    label.innerHTML = `<b>${c.speaker}</b>${c.text}`;
    b.append(cv, label); box.append(b);
    const colour = loadImg(`clips/${c.id}.jpg`);
    colour.then((img) => cv.getContext('2d').drawImage(img, 160 * 7, 80 * 2, 160, 80, 0, 0, 160, 80));
    b.addEventListener('click', async () => {
      box.querySelectorAll('.clip').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      const [col, gray] = await Promise.all([colour, loadImg(`clips/${c.id}.png`)]);
      const frames = spriteToFrames(gray);
      play((i) => vctx.drawImage(col, (i % COLS) * 160, Math.floor(i / COLS) * 80, 160, 80, 0, 0, view.width, view.height));
      drawStrip(frames);
      $('#row-ref').hidden = false; $('#ref').textContent = c.text;
      $('#hyp-grammar').textContent = 'Reading…'; $('#hyp-greedy').textContent = '…';
      showResult(await readLips(frames), c.text);
    });
  }
}

function spriteToFrames(img) {
  const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0);
  const d = x.getImageData(0, 0, c.width, c.height).data, out = new Float32Array(T * H * W);
  for (let i = 0; i < T; i++) {
    const ox = (i % COLS) * W, oy = Math.floor(i / COLS) * H;
    for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) out[i * H * W + y * W + xx] = d[((oy + y) * c.width + ox + xx) * 4] / 255;
  }
  return out;
}

// ---------- webcam ----------
let landmarker = null, video = null, live = false, recording = null;
const pick = (a) => a[Math.floor(Math.random() * a.length)];
const newSentence = () => { $('#say').textContent = SLOTS.map(pick).join(' '); };

async function startCamera() {
  const btn = $('#cam-start'); btn.disabled = true; $('#cam-status').textContent = 'Starting camera…';
  try {
    video = document.createElement('video'); video.playsInline = true; video.muted = true;
    video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
    await video.play();
    $('#cam-status').textContent = 'Loading face tracker…';
    const { FilesetResolver, FaceLandmarker } = await import('./vendor/mediapipe/vision_bundle.mjs');
    const fileset = await FilesetResolver.forVisionTasks(new URL('./vendor/mediapipe/wasm', import.meta.url).href);
    const opts = (delegate) => ({ baseOptions: { modelAssetPath: 'model/face_landmarker.task', delegate }, runningMode: 'VIDEO', numFaces: 1 });
    try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
    catch { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
    btn.hidden = true; $('#cam-rec').hidden = false; $('#cam-status').textContent = '';
    live = true; playing++; $('#screen-msg').hidden = true; requestAnimationFrame(camLoop);
  } catch (e) {
    btn.disabled = false;
    $('#cam-status').textContent = e.name === 'NotAllowedError' ? 'Camera permission was refused.' : 'Camera unavailable: ' + e.message;
  }
}

function mouthOf(lm, w, h) {
  const P = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  const L = P(61), R = P(291), top = P(0), bot = P(17), e1 = P(33), e2 = P(263);
  return {
    cx: ((L.x + R.x) / 2 + (top.x + bot.x) / 2) / 2,
    cy: ((L.y + R.y) / 2 + (top.y + bot.y) / 2) / 2,
    mw: Math.hypot(R.x - L.x, R.y - L.y),
    ang: Math.atan2(e2.y - e1.y, e2.x - e1.x),
  };
}

let lastTs = -1;
function camLoop(now) {
  if (!live || mode !== 'cam') return;
  const vw = video.videoWidth, vh = video.videoHeight;
  let m = null;
  if (video.readyState >= 2 && now > lastTs) {
    lastTs = now;
    const r = landmarker.detectForVideo(video, now);
    if (r.faceLandmarks?.length) m = mouthOf(r.faceLandmarks[0], vw, vh);
  }
  // preview: mirrored, cropped to 2:1
  const sh = vw / 2, sy = (vh - sh) / 2;
  vctx.save(); vctx.translate(view.width, 0); vctx.scale(-1, 1);
  vctx.drawImage(video, 0, sy, vw, sh, 0, 0, view.width, view.height);
  if (m) {
    const k = view.width / vw, bw = m.mw / MOUTH_FRAC;
    vctx.translate(m.cx * k, (m.cy - sy) * k); vctx.rotate(m.ang);
    vctx.strokeStyle = recording ? '#ff4b3a' : '#f4f1ec'; vctx.lineWidth = 2;
    vctx.strokeRect(-bw / 2 * k, -bw / 2 * CENTRE_Y * k, bw * k, bw / 2 * k);
  }
  vctx.restore();
  if (recording && video.readyState >= 2) {
    const want = Math.floor((now - recording.t0) / 40);
    while (recording.frames.length <= want && recording.frames.length < T) recording.frames.push({ bmp: createImageBitmap(video), m });
    if (recording.frames.length >= T) finishRecording();
  }
  if (!m && !recording) $('#cam-status').textContent = 'No face found: face the camera';
  else if (!recording && $('#cam-status').textContent.startsWith('No face')) $('#cam-status').textContent = '';
  requestAnimationFrame(camLoop);
}

async function record() {
  const btn = $('#cam-rec'); btn.disabled = true;
  for (const n of [3, 2, 1]) { $('#count').hidden = false; $('#count').textContent = n; await new Promise((r) => setTimeout(r, 700)); }
  $('#count').hidden = true; $('#rec').hidden = false;
  recording = { t0: performance.now(), frames: [] };
}

async function finishRecording() {
  const rec = recording; recording = null; $('#rec').hidden = true;
  $('#cam-status').textContent = 'Reading…';
  const frames = await Promise.all(rec.frames.map(async (f) => ({ bmp: await f.bmp, m: f.m })));
  const found = frames.filter((f) => f.m).length;
  if (found < T * 0.6) {
    $('#cam-status').textContent = `Your face was tracked in only ${found} of ${T} frames. Try again facing the camera.`;
    $('#cam-rec').disabled = false; return;
  }
  // fill gaps from the nearest tracked frame, smooth the centre, fix scale and angle for the whole clip
  for (let i = 0; i < T; i++) if (!frames[i].m) {
    for (let d = 1; d < T; d++) { const j = [i - d, i + d].find((k) => k >= 0 && k < T && frames[k].m && !frames[k].filled); if (j !== undefined) { frames[i].m = frames[j].m; frames[i].filled = true; break; } }
  }
  const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
  const cropW = med(frames.map((f) => f.m.mw)) / MOUTH_FRAC, ang = med(frames.map((f) => f.m.ang));
  const sm = (key, i) => { let s = 0, n = 0; for (let k = Math.max(0, i - 2); k <= Math.min(T - 1, i + 2); k++) { s += frames[k].m[key]; n++; } return s / n; };

  const big = document.createElement('canvas'); big.width = 160; big.height = 80;
  const bx = big.getContext('2d', { willReadFrequently: true });
  const small = document.createElement('canvas'); small.width = W; small.height = H;
  const sx = small.getContext('2d', { willReadFrequently: true });
  sx.imageSmoothingQuality = 'high'; bx.imageSmoothingQuality = 'high';
  const colour = [], gray = new Float32Array(T * H * W);
  for (let i = 0; i < T; i++) {
    bx.setTransform(1, 0, 0, 1, 0, 0); bx.fillStyle = '#000'; bx.fillRect(0, 0, 160, 80);
    bx.translate(80, 80 * CENTRE_Y); bx.rotate(-ang); bx.scale(160 / cropW, 160 / cropW); bx.translate(-sm('cx', i), -sm('cy', i));
    bx.drawImage(frames[i].bmp, 0, 0);
    frames[i].bmp.close();
    const c = document.createElement('canvas'); c.width = 160; c.height = 80; c.getContext('2d').drawImage(big, 0, 0); colour.push(c);
    sx.drawImage(big, 0, 0, W, H);
    const d = sx.getImageData(0, 0, W, H).data;
    for (let p = 0; p < H * W; p++) gray[i * H * W + p] = (0.299 * d[p * 4] + 0.587 * d[p * 4 + 1] + 0.114 * d[p * 4 + 2]) / 255;
  }
  // match the clip's brightness and contrast to the training crops
  let mean = 0, sq = 0;
  for (const v of gray) { mean += v; sq += v * v; }
  mean /= gray.length; const std = Math.sqrt(Math.max(1e-6, sq / gray.length - mean * mean));
  for (let p = 0; p < gray.length; p++) gray[p] = Math.min(1, Math.max(0, (gray[p] - mean) / std * DATA_STD + DATA_MEAN));

  live = false;
  play((i) => vctx.drawImage(colour[i], 0, 0, view.width, view.height));
  drawStrip(gray);
  const ref = $('#say').textContent;
  $('#row-ref').hidden = false; $('#ref').textContent = ref;
  showResult(await readLips(gray), ref);
  $('#cam-status').textContent = '';
  $('#cam-rec').disabled = false; $('#cam-rec').textContent = 'Record again';
  $('#cam-rec').onclick = () => { live = true; playing++; newSentence(); requestAnimationFrame(camLoop); record(); };
}

// ---------- tabs, results ----------
function setMode(m) {
  mode = m;
  $('#tab-clips').setAttribute('aria-selected', String(m === 'clips'));
  $('#tab-cam').setAttribute('aria-selected', String(m === 'cam'));
  $('#panel-clips').hidden = m !== 'clips'; $('#panel-cam').hidden = m !== 'cam';
  playing++; vctx.clearRect(0, 0, view.width, view.height); $('#screen-msg').hidden = false;
  $('#screen-msg').textContent = m === 'clips' ? 'Pick a clip to play it' : 'Turn on the camera to start';
  $('#row-ref').hidden = true; $('#hyp-grammar').textContent = '–'; $('#hyp-greedy').textContent = '–';
  $('#m-wer').textContent = '–'; $('#m-ms').textContent = '–';
  if (m === 'cam' && landmarker) { live = true; $('#screen-msg').hidden = true; requestAnimationFrame(camLoop); }
}

async function initResults() {
  let r;
  try { r = await (await fetch('model/metrics.json')).json(); } catch { return; }
  const pct = (v) => (v * 100).toFixed(1) + '%';
  const card = (v, k, accent) => `<div class="card${accent ? ' card--accent' : ''}"><div class="card__v">${v}</div><div class="card__k">${k}</div></div>`;
  $('#metric-cards').innerHTML =
    card(pct(r.grammar.wer), 'Word error rate, grammar-constrained decoding', true) +
    card(pct(r.grammar.cer), 'Character error rate, grammar-constrained') +
    card(pct(r.greedy.wer), 'Word error rate, raw greedy decoding') +
    card(pct(r.greedy.cer), 'Character error rate, raw greedy');
  const tb = $('#spk-table tbody');
  tb.innerHTML = r.per_speaker.map((s) => `<tr><td>${s.speaker}</td><td>${s.n.toLocaleString()}</td><td>${pct(s.wer)}</td><td>${pct(s.cer)}</td></tr>`).join('');
  $('#spk-table').hidden = false;
  $('#metric-foot').textContent = `Per-speaker rows use grammar-constrained decoding. Model: ${(r.params / 1e6).toFixed(1)}M parameters, ${r.epochs} epochs on an Apple M5 GPU.`;
}

$('#tab-clips').onclick = () => setMode('clips');
$('#tab-cam').onclick = () => setMode('cam');
$('#cam-start').onclick = startCamera;
$('#cam-rec').onclick = record;
$('#shuffle').onclick = newSentence;
$('#grammar').innerHTML = SLOTS.map((ws, i) => `<div><b>${SLOT_NAMES[i]}</b>${ws.join(', ')}</div>`).join('');
newSentence();
initClips();
initResults();
