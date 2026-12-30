// Connects the camera, the pose model, the skill network and the page.
import { Floor } from "./floor.js";
import { PoseFinder } from "./pose.js";
import { classify, HoldTracker, Namer, normalise, Smoother } from "./skill.js";

const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const JOINT_FOUND = 0.3; // joints the pose model is less sure of count as missing
const SIDES = [[5, 6], [11, 12], [13, 14]]; // shoulders, hips, knees
const DOWN = { feet: "Feet still on the floor", hips: "Hips still on the floor" };
const BONES = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
  [15, 21], [21, 17], [15, 17], [16, 22], [22, 18], [16, 18],
];

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const smoothers = { family: new Smoother(), stage: new Smoother() };
const floor = new Floor();
let namer = null;
const tracker = new HoldTracker();
let models = null;
let run = 0; // goes up whenever a source starts or stops, which ends the old loop
let facing = "environment";
let listed = 0;

async function loadModels() {
  const gpu = Boolean(navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
  const ort = await import(`${RUNTIME}${gpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"}`);
  ort.env.wasm.wasmPaths = RUNTIME;
  const network = await (await fetch("models/skillnet.json")).json();
  const open = async (provider) => {
    const load = (name) =>
      ort.InferenceSession.create(`models/${name}.onnx`, { executionProviders: [provider] });
    // The larger finder is more accurate but needs a graphics chip to keep up.
    const finder = await load(provider === "webgpu" ? "yolo26s-pose" : "yolo26n-pose");
    return new PoseFinder(ort, finder, await load("rtmpose-s-26"));
  };
  const finder = await open(gpu ? "webgpu" : "wasm").catch((error) => {
    if (!gpu) throw error;
    return open("wasm");
  });
  return { finder, network };
}

async function begin(openSource) {
  const mine = ++run;
  $("problem").hidden = true;
  $("start").disabled = true;
  $("start").textContent = "Loading…";
  try {
    // Ask for the camera first: browsers want that to follow directly from the tap.
    await openSource();
    models ??= await loadModels();
    if (mine !== run) return;
    await video.play();
  } catch (error) {
    if (mine === run) stop(explain(error));
    return;
  } finally {
    $("start").disabled = false;
    $("start").textContent = "Start camera";
  }
  $("intro").hidden = true;
  $("controls").hidden = false;
  $("flip").hidden = !video.srcObject;
  $("stop").textContent = "Stop";
  forget();
  namer = new Namer(models.network);
  floor.clear();
  models.finder.reset();
  loop(mine);
}

function forget() {
  smoothers.family.clear();
  smoothers.stage.clear();
}

function explain(error) {
  console.error(error);
  if (error.name === "NotAllowedError") {
    return "The camera is blocked. Allow it in your browser's site settings, then try again.";
  }
  if (error.name === "NotFoundError") return "No camera was found. You can open a video instead.";
  if (error.name === "NotReadableError") return "Another app is using the camera. Close it, then try again.";
  if (error.name === "NotSupportedError" || error.name === "EncodingError") {
    return "This browser can't play that video. Try an MP4 file.";
  }
  if (!navigator.mediaDevices) return "The camera only works on https:// or localhost addresses.";
  return "The models didn't load. Check your connection, then try again.";
}

function release() {
  video.srcObject?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  if (video.src) URL.revokeObjectURL(video.src);
  video.removeAttribute("src");
  document.body.classList.remove("selfie");
}

async function openCamera() {
  release();
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  const actual = stream.getVideoTracks()[0].getSettings().facingMode;
  // Laptop cameras do not report a direction; they face the person too.
  document.body.classList.toggle("selfie", actual !== "environment");
}

async function openFile(file) {
  release();
  video.src = URL.createObjectURL(file);
}

function stop(problem) {
  run++;
  tracker.end();
  release();
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  delete document.documentElement.dataset.holding;
  $("intro").hidden = false;
  $("controls").hidden = true;
  $("guesses").replaceChildren();
  $("speed").textContent = "";
  say("Ready");
  $("timer").textContent = "0.0";
  listHolds();
  if (problem) {
    $("problem").textContent = problem;
    $("problem").hidden = false;
  }
}

async function loop(mine) {
  const { finder, network } = models;
  let shown = 0;
  let since = performance.now();
  while (mine === run) {
    await new Promise(requestAnimationFrame);
    if (video.ended) {
      tracker.end();
      delete document.documentElement.dataset.holding;
      say("Video finished");
      $("stop").textContent = "Close video";
      listHolds();
      return;
    }
    const { videoWidth: width, videoHeight: height } = video;
    if (!width) continue;
    const time = video.srcObject ? performance.now() / 1000 : video.currentTime;
    const person = await finder.find(video, width, height);
    if (mine !== run) return;
    show(person, network, width, height, time);

    shown++;
    const now = performance.now();
    if (now - since > 1000) {
      $("speed").textContent = `${Math.round((shown * 1000) / (now - since))} frames a second`;
      shown = 0;
      since = now;
    }
  }
}

function show(person, network, width, height, time) {
  draw(person, width, height);
  const whole =
    person && SIDES.every((pair) => pair.some((joint) => person.joints[joint][2] >= JOINT_FOUND));
  if (!whole) {
    forget();
    tracker.update(time, null, 0);
    $("guesses").replaceChildren();
    settle(time, person ? "Step back so your whole body is in view" : "Looking for you", true);
    return;
  }

  const inputs = normalise(person.joints, width / height, JOINT_FOUND);
  const raw = classify(network, inputs);
  const smooth = {
    family: smoothers.family.add(time, raw.family),
    stage: smoothers.stage.add(time, raw.stage),
  };
  const seen = namer.likeliest(smooth.family);
  const pixels = person.joints.map(([x, y, confidence]) => [x * width, y * height, confidence]);
  floor.watch(time, pixels, JOINT_FOUND, seen.probability > 0.6 ? seen.id : "none");
  const { family, skill, probability } = namer.name(smooth, floor.satUp());
  const down = floor.touching(family);
  tracker.update(time, down ? null : skill, probability);
  const ranked = network.families
    .map(({ name }, i) => ({ name, probability: smooth.family[i] }))
    .sort((a, b) => b.probability - a.probability);
  $("guesses").replaceChildren(...ranked.slice(0, 3).map(guess));
  settle(time, down ? DOWN[down] : "No skill", Boolean(down));
}

// Shows the current hold, or `otherwise` when there is none.
function settle(time, otherwise, hint = false) {
  const hold = tracker.current;
  document.documentElement.toggleAttribute("data-holding", Boolean(hold));
  say(hold ? hold.skill : otherwise, hint && !hold);
  $("timer").textContent = (hold ? time - hold.began : 0).toFixed(1);
  listHolds();
}

function say(text, hint = false) {
  const words = text[0].toUpperCase() + text.slice(1);
  if ($("skill").textContent !== words) $("skill").textContent = words;
  $("skill").classList.toggle("hint", hint);
}

function guess({ name, probability }) {
  const item = document.createElement("li");
  item.style.setProperty("--share", `${Math.round(probability * 100)}%`);
  item.append(name, Object.assign(document.createElement("span"), {
    textContent: `${Math.round(probability * 100)}%`,
  }));
  return item;
}

function listHolds() {
  for (; listed < tracker.finished.length; listed++) {
    const { skill, seconds } = tracker.finished[listed];
    const item = document.createElement("li");
    item.append(
      skill[0].toUpperCase() + skill.slice(1),
      Object.assign(document.createElement("span"), { textContent: `${seconds.toFixed(1)}s` }),
    );
    $("holds").prepend(item);
  }
  $("empty").hidden = listed > 0;
}

function draw(person, width, height) {
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  const c = overlay.getContext("2d");
  c.clearRect(0, 0, width, height);
  if (!person) return;
  const at = ([x, y]) => [x * width, y * height];
  const seen = (i) => person.joints[i][2] >= JOINT_FOUND;
  c.lineWidth = Math.max(width, height) / 200;
  c.lineCap = "round";
  c.strokeStyle = "#ffcf33";
  c.beginPath();
  for (const [a, b] of BONES) {
    if (!seen(a) || !seen(b)) continue;
    c.moveTo(...at(person.joints[a]));
    c.lineTo(...at(person.joints[b]));
  }
  c.stroke();
  c.fillStyle = "#ffffff";
  person.joints.forEach((joint, i) => {
    if (!seen(i)) return;
    c.beginPath();
    c.arc(...at(joint), c.lineWidth, 0, 2 * Math.PI);
    c.fill();
  });
}

$("start").addEventListener("click", () => begin(openCamera));
$("stop").addEventListener("click", () => stop());
$("flip").addEventListener("click", () => {
  facing = facing === "environment" ? "user" : "environment";
  begin(openCamera);
});
$("file").addEventListener("change", ({ target }) => {
  const [file] = target.files;
  target.value = "";
  if (file) begin(() => openFile(file));
});
