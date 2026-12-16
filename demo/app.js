// Lip Reader demo: everything runs in the browser.
// Test clips are sprite sheets of the exact model input. Webcam: MediaPipe finds the mouth, the crop matches GRID's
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
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
// token: bumped by every clip pick, recording and mode switch, so a slow result from older work is dropped
let token = 0, playId = 0, speed = 1, replay = null, stripImg = null;
const caption = (t) => { $('#caption').textContent = t; };
const message = (t) => { $('#screen-msg').hidden = !t; $('#screen-msg').textContent = t; };
const status = (t) => { $('#cam-status').textContent = t; };
const CAM_NOTE = $('#cam-status').textContent;

// ---------- model ----------
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
const modelReady = (async () => {
  const res = await fetch('model/lipreader.onnx');
  if (!res.ok) throw new Error(res.status);
  const total = +res.headers.get('content-length'), reader = res.body.getReader(), parts = [];
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) $('#load').textContent = `Loading the model… ${Math.min(99, Math.round(100 * got / total))}%`;
  }
  const s = await ort.InferenceSession.create(new Uint8Array(await new Blob(parts).arrayBuffer()), { executionProviders: ['wasm'] });
  await s.run({ frames: new ort.Tensor('float32', new Float32Array(T * H * W), [1, 1, T, H, W]) }); // warm-up, so the first time shown is honest
  $('#load').hidden = true;
  return s;
})();
modelReady.catch(() => { $('#load').textContent = 'The model could not load. Check your connection and reload the page.'; });

async function readLips(frames) {
  const session = await modelReady;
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

async function read(id, frames, ref) {
  caption('Reading…'); $('#stats').textContent = '';
  let res;
  try { res = await readLips(frames); } catch { if (id === token) caption(''); return; }
  if (id !== token) return;
  const said = ref.split(' '), got = res.grammar.split(' '); // the grammar decoder always returns six words
  const right = got.filter((w, i) => w === said[i]).length;
  caption(res.grammar);
  $('#slots').innerHTML = SLOT_NAMES.map((n, i) => got[i] === said[i]
    ? `<tr><th scope="row">${n}</th><td>${said[i]}</td><td>${got[i]}</td></tr>`
    : `<tr><th scope="row">${n}</th><td>${said[i]}</td><td class="miss">${got[i]}<span class="sr"> (wrong)</span></td></tr>`).join('');
  $('#raw').textContent = res.greedy || '(nothing)';
  $('#readout').hidden = false;
  $('#stats').textContent = `${right} of 6 words right · read in ${res.ms.toFixed(0)} ms`;
  $('#announce').textContent = `Model read: ${res.grammar}. ${right} of 6 words right.`;
}

// ---------- playback ----------
function setStrip(gray) { // 15 of the 75 frames, every 5th, as a 5 × 3 grid
  stripImg = sctx.createImageData(W * 5, H * 3);
  for (let k = 0; k < 15; k++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const o = ((Math.floor(k / 5) * H + y) * W * 5 + (k % 5) * W + x) * 4;
    stripImg.data[o] = stripImg.data[o + 1] = stripImg.data[o + 2] = gray[k * 5 * H * W + y * W + x] * 255;
    stripImg.data[o + 3] = 255;
  }
  $('#seen').hidden = false;
  drawStrip(-1);
}

function drawStrip(i) { // i: the playing frame, outlined in the grid; -1 for none
  sctx.putImageData(stripImg, 0, 0);
  if (i < 0) return;
  const k = Math.floor(i / 5);
  sctx.strokeStyle = '#ffd84a'; sctx.lineWidth = 3;
  sctx.strokeRect((k % 5) * W + 1.5, Math.floor(k / 5) * H + 1.5, W - 3, H - 3);
}

function play(draw, still = false) { // plays the 75 frames once at 25 fps (or half speed); still: show one frame
  const id = ++playId, t0 = performance.now();
  replay = draw; message(''); $('#controls').hidden = false;
  if (still) { draw(T >> 1); return; }
  const step = (now) => {
    if (id !== playId) return;
    const i = Math.min(T - 1, Math.floor((now - t0) * speed / 40));
    draw(i); drawStrip(i < T - 1 ? i : -1);
    if (i < T - 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------- test clips ----------
const loadImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });

async function initClips() {
  let clips;
  try { clips = await (await fetch('clips/clips.json')).json(); }
  catch { $('#clips').textContent = 'The test clips could not load. Reload the page to try again.'; return; }
  const rows = {};
  for (const c of clips) {
    const row = rows[c.speaker] ??= $('#clips').appendChild(Object.assign(document.createElement('div'), { className: 'spk', innerHTML: `<span>${c.speaker}</span>` }));
    const b = Object.assign(document.createElement('button'), { className: 'clip', type: 'button', onclick: () => pickClip(c, b) });
    b.setAttribute('aria-pressed', 'false');
    b.setAttribute('aria-label', `Speaker ${c.speaker}, sentence ${row.children.length}`);
    const cv = Object.assign(document.createElement('canvas'), { width: 160, height: 80 });
    b.append(cv); row.append(b);
    c.colour = loadImg(`clips/${c.id}.jpg`);
    c.colour.then((img) => cv.getContext('2d').drawImage(img, 160 * 7, 80 * 2, 160, 80, 0, 0, 160, 80), () => {});
  }
  pickClip(clips[0], $('.clip'), true); // open on a real result instead of an empty screen
}

async function pickClip(c, b, auto = false) {
  const id = ++token;
  document.querySelectorAll('.clip').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  let col, frames;
  try { [col, frames] = await Promise.all([c.colour, loadImg(`clips/${c.id}.png`).then(spriteToFrames)]); }
  catch { if (id === token) message('This clip could not load. Try another one.'); return; }
  if (id !== token) return;
  setStrip(frames);
  play((i) => vctx.drawImage(col, (i % COLS) * 160, Math.floor(i / COLS) * 80, 160, 80, 0, 0, view.width, view.height), auto && reduced);
  if (!auto && innerWidth <= 900) $('.screen').scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' });
  read(id, frames, c.text);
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
let landmarker = null, video = null, stream = null, live = false, recording = null, sentence = '';
const pick = (a) => a[Math.floor(Math.random() * a.length)];
const newSentence = () => { sentence = SLOTS.map(pick).join(' '); $('#say').textContent = sentence; };

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return status('This browser does not allow camera access on this page. Open it in Chrome, Safari or Firefox.');
  const id = token, btn = $('#cam-start');
  btn.disabled = true; status('Starting the camera…');
  try {
    const s = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
    if (id !== token) return s.getTracks().forEach((t) => t.stop()); // the user left webcam mode meanwhile
    stream = s;
    video ??= Object.assign(document.createElement('video'), { playsInline: true, muted: true });
    video.srcObject = stream; await video.play();
    if (!landmarker) {
      status('Loading the face tracker…');
      const { FilesetResolver, FaceLandmarker } = await import('./vendor/mediapipe/vision_bundle.mjs');
      const fileset = await FilesetResolver.forVisionTasks(new URL('./vendor/mediapipe/wasm', import.meta.url).href);
      const opts = (delegate) => ({ baseOptions: { modelAssetPath: 'model/face_landmarker.task', delegate }, runningMode: 'VIDEO', numFaces: 1 });
      try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
      catch { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
    }
    if (id !== token) return;
    btn.hidden = true;
    for (const s of ['#cam-rec', '#cam-stop', '#shuffle', '#prompt']) $(s).hidden = false;
    status(''); message(''); live = true; playId++; requestAnimationFrame(camLoop);
  } catch (e) {
    stopCamera();
    status(e.name === 'NotAllowedError' ? 'Camera access is blocked. Allow it from the camera icon in the address bar, then press Turn on camera again.'
      : e.name === 'NotFoundError' ? 'No camera was found. Connect one, or try the held-out speakers instead.'
      : 'The camera could not start. Close other apps that use it, then try again.');
  }
}

function stopCamera() {
  token++; live = false; recording = null;
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  for (const s of ['#cam-rec', '#cam-stop', '#shuffle', '#prompt', '#count', '#rec']) $(s).hidden = true;
  $('#cam-start').hidden = false;
  for (const s of ['#cam-start', '#cam-rec', '#shuffle']) $(s).disabled = false;
  $('#cam-rec').textContent = 'Record 3 seconds';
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

function camLoop(now) {
  if (!live) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  let m = null;
  if (video.readyState >= 2) {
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
    vctx.strokeStyle = recording ? '#ff4b3a' : '#ffd84a'; vctx.lineWidth = 2;
    vctx.strokeRect(-bw / 2 * k, -bw / 2 * CENTRE_Y * k, bw * k, bw / 2 * k);
  }
  vctx.restore();
  if (recording && video.readyState >= 2) {
    const want = Math.floor((now - recording.t0) / 40);
    while (recording.frames.length <= want && recording.frames.length < T) recording.frames.push({ bmp: createImageBitmap(video), m });
    if (recording.frames.length >= T) finishRecording();
  } else caption(!m ? 'No face found: face the camera' : m.mw < vw * 0.06 ? 'Move closer to the camera' : '');
  requestAnimationFrame(camLoop);
}

async function record() {
  const id = token;
  for (const s of ['#cam-rec', '#shuffle']) $(s).disabled = true;
  if (!live) { live = true; playId++; requestAnimationFrame(camLoop); }
  $('#controls').hidden = true; $('#stats').textContent = '';
  for (const n of [3, 2, 1]) {
    $('#count').hidden = false; $('#count').textContent = n;
    await new Promise((r) => setTimeout(r, 700));
    if (id !== token) return;
  }
  $('#count').hidden = true; $('#rec').hidden = false; caption('');
  recording = { t0: performance.now(), frames: [] };
}

async function finishRecording() {
  const rec = recording, id = token; recording = null; $('#rec').hidden = true;
  live = false; caption('Reading…');
  const frames = await Promise.all(rec.frames.map(async (f) => ({ bmp: await f.bmp, m: f.m })));
  if (id !== token) return;
  const found = frames.filter((f) => f.m).length;
  const done = () => { for (const s of ['#cam-rec', '#shuffle']) $(s).disabled = false; $('#cam-rec').textContent = 'Record again'; };
  if (found < T * 0.6) {
    caption(''); status(`Your face was tracked in only ${found} of ${T} frames. Face the camera and record again.`);
    live = true; requestAnimationFrame(camLoop); return done();
  }
  status('');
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

  setStrip(gray);
  play((i) => vctx.drawImage(colour[i], 0, 0, view.width, view.height));
  read(id, gray, sentence);
  done();
}

// ---------- modes, results ----------
function setMode(m) {
  stopCamera(); playId++;
  vctx.clearRect(0, 0, view.width, view.height); caption(''); $('#stats').textContent = '';
  for (const s of ['#readout', '#seen', '#controls']) $(s).hidden = true;
  $('#mode-clips').setAttribute('aria-pressed', String(m === 'clips'));
  $('#mode-cam').setAttribute('aria-pressed', String(m === 'cam'));
  $('#panel-clips').hidden = m !== 'clips'; $('#panel-cam').hidden = m !== 'cam';
  document.querySelectorAll('.clip').forEach((x) => x.setAttribute('aria-pressed', 'false'));
  message(m === 'clips' ? 'Pick a clip to play it' : 'Turn on the camera to start'); status(CAM_NOTE);
}

async function initResults() {
  let r;
  try { r = await (await fetch('model/metrics.json', { cache: 'no-cache' })).json(); }
  catch { $('#headline').textContent = 'The result numbers could not load. Reload the page to try again.'; return; }
  const pct = (v) => (v * 100).toFixed(1) + '%';
  // the grammar decoder always outputs six words, so word error rate is the share of words read wrong
  $('#headline').innerHTML = `It reads <b>${pct(1 - r.grammar.wer)}</b> of words correctly. Picking the most common word for each slot gets <b>${pct(1 - r.guess_wer)}</b>.`;
  $('#bars').innerHTML = r.per_slot.map((v, i) => `<div class="bar"><span>${SLOT_NAMES[i]}</span><i style="--v:${v}"></i><b>${pct(v)}</b></div>`).join('');
  $('#spk').innerHTML = r.per_speaker.map((s) => `<tr><td>${s.speaker}</td><td>${s.n.toLocaleString()}</td><td>${pct(s.wer)}</td><td>${pct(s.cer)}</td></tr>`).join('');
  $('#metric-foot').textContent = `Without the grammar step, the letter-by-letter output has a ${pct(r.greedy.wer)} word error rate. Model: ${(r.params / 1e6).toFixed(1)}M parameters, checkpoint after ${r.epochs} of 20 training passes.`;
  $('#more').hidden = false;
}

$('#mode-clips').onclick = () => setMode('clips');
$('#mode-cam').onclick = () => setMode('cam');
$('#cam-start').onclick = startCamera;
$('#cam-rec').onclick = record;
$('#cam-stop').onclick = () => setMode('cam');
$('#shuffle').onclick = newSentence;
$('#replay').onclick = () => play(replay);
$('#slow').onclick = (e) => { speed = speed === 1 ? 0.5 : 1; e.currentTarget.setAttribute('aria-pressed', String(speed < 1)); play(replay); };
document.addEventListener('visibilitychange', () => { if (document.hidden && stream) setMode('cam'); });
$('#grammar').innerHTML = SLOTS.map((ws, i) => `<div><dt>${SLOT_NAMES[i]}</dt><dd>${ws.join(', ')}</dd></div>`).join('');
newSentence();
initClips();
initResults();
