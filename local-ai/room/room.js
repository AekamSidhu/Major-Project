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

// One WebSocket to the room; messages are JSON objects with a "type".
export function connect(room, role, key, name, onMessage, extra = {}) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const q = new URLSearchParams({ role, k: key, name: name || "", ...extra });
  const ws = new WebSocket(`${proto}://${location.host}/ws/${room}?${q}`);
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  return { send: (m) => ws.readyState === 1 && ws.send(JSON.stringify(m)), ws };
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

/**
 * The interviewer's segments that make the question of an answer: those that began before the
 * candidate did. Segments are timed by when they were spoken, not when their text came back, so a
 * question still being transcribed when the candidate starts is kept; a murmur during the answer
 * (begins after the candidate) is not. `heard` is [{start, text, job}] in the order sent.
 */
export function questionAsked(heard, answerStart) {
  return heard.filter((r) => r.start < answerStart);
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
