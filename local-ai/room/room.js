// Shared by the host and guest pages: media, signaling and the peer connection.
// Video and audio go browser to browser (WebRTC); the server only relays the
// offer, answer and network candidates between the two pages.

// STUN finds a direct route across NATs. When the interviewer set up a TURN relay (room/ice.py), the
// server's "hello" adds it, so calls still connect when the networks block a direct route (mobile
// data, phone hotspots); the relay passes on encrypted media it cannot read.
let ice = [{ urls: "stun:stun.l.google.com:19302" }];

/** Use the ICE servers from the server's "hello" message (kept as they were when it has none). */
export function useIce(servers) {
  if (Array.isArray(servers) && servers.length) ice = servers;
}

/** "relayed" or "direct" once connected (from the selected candidate pair), null when unknown. */
export async function route(pc) {
  try {
    const stats = await pc.getStats();
    let pair = null;
    stats.forEach((s) => {
      if (s.type === "transport" && s.selectedCandidatePairId) pair = stats.get(s.selectedCandidatePairId);
    });
    if (!pair) stats.forEach((s) => { if (s.type === "candidate-pair" && s.nominated && s.state === "succeeded") pair = s; });
    const local = pair && stats.get(pair.localCandidateId), remote = pair && stats.get(pair.remoteCandidateId);
    if (!local || !remote) return null;
    return local.candidateType === "relay" || remote.candidateType === "relay" ? "relayed" : "direct";
  } catch {
    return null;
  }
}

// Camera and microphone, or with ?fake=1 a generated picture and tone (for testing without devices).
export async function getMedia() {
  if (new URLSearchParams(location.search).has("fake")) return fakeMedia();
  return navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: { echoCancellation: true, noiseSuppression: true },
  });
}

/** Mirror a self view only when it is a real camera, so the test picture's label stays readable. */
export function showSelf(video, stream) {
  video.classList.add("waiting-frame");
  video.onloadeddata = () => video.classList.remove("waiting-frame");
  video.srcObject = stream;
  video.classList.toggle("mirror", !stream.isTest);
}

function fakeMedia() {
  const canvas = Object.assign(document.createElement("canvas"), { width: 640, height: 360 });
  const g = canvas.getContext("2d");
  const label = location.pathname.startsWith("/host")
    ? "interviewer (test video)"
    : "candidate (test video)";
  (function draw(t) {
    g.fillStyle = "#2a2f2d";
    g.fillRect(0, 0, 640, 360);
    g.fillStyle = "#7cc4ae";
    g.beginPath();
    g.arc(320 + 150 * Math.sin(t / 900), 180, 40, 0, 7);
    g.fill();
    g.fillStyle = "#fff";
    g.font = "20px sans-serif";
    g.fillText(label, 20, 340);
    requestAnimationFrame(draw);
  })(0);
  const stream = canvas.captureStream(15);
  const ctx = new AudioContext(),
    osc = ctx.createOscillator(),
    gain = ctx.createGain(),
    dest = ctx.createMediaStreamDestination();
  osc.frequency.value = 220;
  gain.gain.value = 0.05;
  osc.connect(gain).connect(dest);
  osc.start();
  stream.addTrack(dest.stream.getAudioTracks()[0]);
  stream.isTest = true;
  return stream;
}

// The signaling connection to the room; messages are JSON objects with a "type". It heals itself: a
// dropped socket (a locked phone, a tunnel or mobile-network blip) reconnects with backoff, a link that
// went silent is noticed by the missing "pong" and replaced, and coming back to the tab or online
// retries at once. The same page keeps one session id, so the server can tell a reconnect from a reload.
// `onStatus(state, code)`: "open", "reconnecting", or "closed" (invalid link 4403, opened elsewhere 4000, left).
export function connect(room, role, key, name, onMessage, extra = {}, onStatus = () => {}) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const session = Math.random().toString(36).slice(2, 12);
  const q = new URLSearchParams({ role, k: key, name: name || "", s: session, ...extra });
  const url = `${proto}://${location.host}/ws/${room}?${q}`;
  let attempt = 0, lastPong = 0, retry = null;
  const signal = {
    ws: null,
    closed: false,
    send: (m) => !!(signal.ws && signal.ws.readyState === 1 && (signal.ws.send(JSON.stringify(m)), true)),
    /** Leave for good: the other side is told at once instead of waiting out the grace period. */
    close: () => {
      if (signal.closed) return;
      signal.send({ type: "bye" });
      signal.closed = true;
      clearTimeout(retry);
      clearInterval(keepalive);
      if (signal.ws) setTimeout(() => signal.ws && signal.ws.close(1000), 200);
      onStatus("closed", 1000);
    },
  };
  function lost(ws, code) {
    if (signal.ws !== ws || signal.closed) return;
    signal.ws = null;
    try { ws.close(); } catch { /* already closing */ }
    if (code === 4403 || code === 4000) { signal.closed = true; clearInterval(keepalive); onStatus("closed", code); return; }
    onStatus("reconnecting", code);
    clearTimeout(retry);
    retry = setTimeout(open, Math.min(5000, 500 * 2 ** attempt++));
  }
  function open() {
    if (signal.closed) return;
    clearTimeout(retry);
    const ws = new WebSocket(url);
    signal.ws = ws;
    ws.onopen = () => { attempt = 0; lastPong = Date.now(); onStatus("open"); };
    ws.onmessage = (e) => {
      if (signal.ws !== ws) return;
      const m = JSON.parse(e.data);
      if (m.type === "pong") { lastPong = Date.now(); return; }
      onMessage(m);
    };
    ws.onclose = (e) => lost(ws, e.code);
  }
  const keepalive = setInterval(() => {
    const ws = signal.ws;
    if (!ws || ws.readyState !== 1) return;
    if (Date.now() - lastPong > 25000) { lost(ws, "silent"); return; } // a dead link the browser has not noticed yet
    signal.send({ type: "ping" });
  }, 8000);
  const now = () => { if (!signal.closed && (!signal.ws || signal.ws.readyState > 1)) { attempt = 0; open(); } };
  addEventListener("online", now);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") now(); });
  open();
  return signal;
}

/** True while the call itself (the media) is up. */
export const live = (pc) => !!pc && pc.connectionState === "connected";

/**
 * Restart ICE on an existing call: new routes (including the relay) without a new call, so the other
 * side's video comes back in place. An offer still waiting for its answer is rolled back first.
 */
export async function restartCall(pc, signal) {
  if (!pc || pc.signalingState === "closed") return false;
  if (pc.signalingState === "have-local-offer") await pc.setLocalDescription({ type: "rollback" });
  if (pc.signalingState !== "stable") return false;
  pc.restartIce();
  await pc.setLocalDescription(await pc.createOffer({ iceRestart: true }));
  return signal.send({ type: "offer", sdp: pc.localDescription, restart: true });
}

// A peer connection carrying `local` tracks; `onTrack(stream)` gets the other side's media.
export function makePeer(local, signal, onTrack, onState) {
  // ?relay=1 sends everything through the relay: for testing that the TURN setup works.
  const policy = new URLSearchParams(location.search).has("relay") ? "relay" : "all";
  const pc = new RTCPeerConnection({ iceServers: ice, iceTransportPolicy: policy });
  local.getTracks().forEach((t) => pc.addTrack(t, local));
  pc.ontrack = (e) => onTrack(e.streams[0]);
  pc.onicecandidate = (e) => e.candidate && signal.send({ type: "ice", candidate: e.candidate });
  pc.onconnectionstatechange = () => onState && onState(pc.connectionState);
  return pc;
}

export async function handleSignal(pc, signal, m) {
  if (m.type === "offer") {
    await pc.setRemoteDescription(m.sdp);
    await pc.setLocalDescription(await pc.createAnswer());
    signal.send({ type: "answer", sdp: pc.localDescription });
  } else if (m.type === "answer") {
    await pc.setRemoteDescription(m.sdp);
  } else if (m.type === "ice" && m.candidate) {
    try {
      await pc.addIceCandidate(m.candidate);
    } catch (e) {
      console.warn("ice", e);
    }
  }
}

/** Seconds of interviewer silence that separate the question from whatever was said before it. */
export const QUESTION_GAP_S = 8;

/**
 * The interviewer's segments that make the question of an answer: those that began before the
 * candidate did. Segments are timed by when they were spoken, not when their text came back, so a
 * question still being transcribed when the candidate starts is kept; a murmur during the answer
 * (begins after the candidate) is not. `heard` is [{start, text, job}] in the order sent.
 */
export function questionAsked(heard, answerStart) {
  // Only the interviewer's last stretch of speech before the answer: a pause of more than
  // QUESTION_GAP_S ends it. Before the first answer `heard` holds everything the interviewer's mic
  // picked up since the page opened (small talk, and noise Whisper turns into "Thank you."), which
  // is not the question. `end` is optional (a segment without it is measured from its start).
  const before = heard.filter((r) => r.start < answerStart);
  const byStart = [...before].sort((a, b) => a.start - b.start);
  let from = 0;
  for (let i = byStart.length - 1; i > 0; i--) {
    const prev = byStart[i - 1];
    if (byStart[i].start - (prev.end ?? prev.start) > QUESTION_GAP_S) { from = i; break; }
  }
  const cutoff = byStart.length ? byStart[from].start : Infinity;
  return before.filter((r) => r.start >= cutoff);
}

/** The question's text from the segments that make it. The early and the closing request both use it, so they match. */
export function questionText(asked) {
  return asked
    .map((r) => r.text)
    .filter(Boolean)
    .join(" ");
}

/**
 * Once every transcript of the question is back, send its text so the reference answers start during
 * the candidate's answer. Nothing is sent if the answer has closed meanwhile (`isOpen()` is false): the
 * close sends the question itself. A late segment that changes the text is handled at close, which
 * then asks for new references.
 */
export async function referencesWhenAsked(asked, isOpen, send) {
  await Promise.allSettled(asked.map((r) => r.job));
  const question = questionText(asked);
  if (question && isOpen()) await send(question);
  return question;
}

export function toggleTrack(stream, kind) {
  const track = stream.getTracks().find((t) => t.kind === kind);
  if (track) track.enabled = !track.enabled;
  return track ? track.enabled : false;
}
