// Connects the camera, the pose model, the skill network and the pages.
import { downloader, NEEDS, RUNTIME } from "./download.js";
import { compact, Holds, likeliest, NOT_A_SKILL } from "./holds.js";
import { Figure, SKILLS } from "./figure.js";
import { Floor } from "./floor.js";
import { Follower } from "./follow.js";
import { advise, measure, summary } from "./form.js";
import { PoseFinder } from "./pose.js";
import { classify, HoldTracker, Namer, normalise, Smoother, title } from "./skill.js";
import { Adviser } from "./view.js";

const JOINT_FOUND = 0.3; // joints the pose model is less sure of count as missing
const FIRST_GOAL = 10; // seconds that fill the line before there is a best to beat
const BODY = "body"; // where the choice between the lines and the 3D body is kept
const STAYS = 1; // seconds the drawing stays up while the athlete is lost, as a hold does
const PAIRS = [[5, 6], [11, 12], [13, 14]]; // shoulders, hips, knees
const WAITING = {
  feet: ["Lift your feet", "The clock starts when they leave the floor."],
  hips: ["Lift your hips", "The clock starts when they leave the floor."],
};

const $ = (id) => document.getElementById(id);
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const percent = (share) => `${Math.round(share * 100)}%`;
const withArticle = (name) => `${["iron cross", "L-sit"].includes(name) ? "an" : "a"} ${name}`;
const make = (tag, properties) => Object.assign(document.createElement(tag), properties);

const video = $("video");
const smoothers = { family: new Smoother(), stage: new Smoother() };
const adviser = new Adviser();
const follower = new Follower();
const floor = new Floor();
const tracker = new HoldTracker();
const saved = new Holds(() => localStorage);
const mover = new Figure($("body"));
mover.fill = 0;
let namer = null;
let models = null;
let loading = null; // the models on their way, so stopping and starting again does not fetch them twice
let run = 0; // goes up whenever a source starts or stops, which ends the old loop
let running = false;
let facing = "environment";
let session; // the set being filmed or looked at; undefined means the last one saved
let evidence = null; // what was seen during the current hold
let collected = 0; // how many of the tracker's finished holds have been saved
let drawn = null; // the body on the screen and the view around it
let lastSeen = 0; // when the camera last saw the athlete, in seconds
let lastRead = null; // the joints it saw then, in pixels of the picture on the screen
let body3d = null; // the 3D body, once it has loaded
let loading3d = null; // what the 3D body needs, on its way
let wants3d = false; // whether to draw the 3D body and not the lines
try {
  wants3d = localStorage.getItem(BODY) === "3d";
} catch {} // storage is blocked

async function loadModels() {
  const gpu = Boolean(navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)));
  const get = downloader(NEEDS[gpu ? "webgpu" : "wasm"], (share) => {
    $("loading").value = share;
    $("tip").textContent = share < 1 ? percent(share) : "Starting up";
  });
  // Everything is asked for at once, so the bar moves from the start.
  const runtime = import(`${RUNTIME}${gpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"}`);
  const open = async (provider) => {
    const [ort, binary, ...files] = await Promise.all([runtime, ...Object.keys(NEEDS[provider]).map(get)]);
    ort.env.wasm.wasmPaths = RUNTIME;
    ort.env.wasm.wasmBinary ??= binary.buffer;
    const session = (file) => ort.InferenceSession.create(file, { executionProviders: [provider] });
    // The first is the finder. The larger one is more accurate but needs a graphics chip to keep up.
    const finder = await session(files[0]);
    return new PoseFinder(ort, finder, await session(files[1]));
  };
  const [finder, network] = await Promise.all([
    open(gpu ? "webgpu" : "wasm").catch((error) => {
      if (!gpu) throw error;
      console.warn("The graphics chip can't run the models; using the processor.", error);
      return open("wasm");
    }),
    fetch("models/skillnet.json").then((response) => response.json()),
  ]);
  return { finder, network };
}

// ---- Pages ----

// The address says which page is showing, so the browser's back button works.
function route() {
  const page = { "#live": "live", "#holds": "holds" }[location.hash] ?? "home";
  if (page === "live" && !running) return location.replace("#");
  if (page !== "live" && running) finish();
  const changed = $(page).hidden;
  for (const id of ["home", "live", "holds"]) $(id).hidden = id !== page;
  $("to-holds").hidden = !saved.all.length;
  if (page === "holds") review();
  if (!changed) return;
  if (page !== "home") {
    scrollTo(0, 0);
    $(page).querySelector("h1").focus({ preventScroll: true });
  } else if (location.hash.length > 1) {
    document.querySelector(location.hash)?.scrollIntoView();
  }
}

// Ends filming. The page to show next is up to the caller.
function finish() {
  run++;
  running = false;
  tracker.end();
  collect();
  release();
  delete document.documentElement.dataset.holding;
}

async function begin(openSource) {
  const mine = ++run;
  const buttons = document.querySelectorAll(".start");
  $("problem").hidden = true;
  buttons.forEach((button) => (button.disabled = true));
  try {
    // Ask for the camera first: browsers want that to follow directly from the tap.
    await openSource();
    if (mine !== run) return;
    if (!running) session = Date.now(); // switching camera carries on with the same set
    running = true;
    forget();
    say("Getting ready", models ? "" : "The first time takes a little longer.");
    showTime(0);
    $("goal").textContent = "";
    $("body").classList.add("gone");
    $("flip").hidden = !video.srcObject;
    location.hash = "live";
    $("loading").hidden = Boolean(models);
    models ??= await (loading ??= loadModels().catch((error) => {
      loading = null;
      throw error;
    }));
    $("loading").hidden = true;
    if (mine !== run) return;
    await video.play();
  } catch (error) {
    if (mine !== run) return;
    if (running) finish();
    $("problem").textContent = explain(error);
    $("problem").hidden = false;
    location.replace("#");
    route();
    $("problem").scrollIntoView({ block: "center" });
    return;
  } finally {
    buttons.forEach((button) => (button.disabled = false));
  }
  namer = new Namer(models.network);
  adviser.clear();
  floor.clear();
  models.finder.reset();
  follower.clear();
  if (wants3d) choose3d(true);
  else get3d().catch(() => {}); // ready for when it is chosen; if this fails, choosing it tries again
  animate(mine);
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
  video.classList.remove("selfie");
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
  video.classList.toggle("selfie", actual !== "environment");
}

async function openFile(file) {
  release();
  video.src = URL.createObjectURL(file);
}

// ---- Live ----

async function loop(mine) {
  const { finder, network } = models;
  while (mine === run) {
    await new Promise(requestAnimationFrame);
    if (mine !== run) return;
    if (video.ended) return location.replace("#holds");
    const { videoWidth: width, videoHeight: height } = video;
    if (!width) continue;
    const time = video.srcObject ? performance.now() / 1000 : video.currentTime;
    const person = await finder.find(video, width, height, time);
    if (mine !== run) return;
    show(person, network, width, height, time);
  }
}

function show(person, network, width, height, time) {
  const whole =
    person && PAIRS.every((pair) => pair.some((joint) => person.joints[joint][2] >= JOINT_FOUND));
  if (!whole) {
    forget();
    tracker.update(time, null, 0);
    collect();
    const hidden = models.finder.unread > 1; // someone is there, but not from an angle that can be read
    const looking = hidden
      ? ["Move the camera", "Your joints can’t be read from this angle. Film from more to the side."]
      : ["Looking for you", ""];
    settle(time, person ? ["Step back", "Your whole body needs to be in view."] : looking);
    follow(person, width, height);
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
  const { family, skill, version, probability } = namer.name(smooth, floor.satUp());
  const down = floor.touching(family);
  tracker.update(time, down ? null : skill, probability, { family, clear: version !== null });
  const advice = skill && !down ? adviser.add(time, pixels, family, version) : "";
  collect();
  follow(person, width, height);
  const same = !down && tracker.current?.family === family; // false during a wobble
  if (same) remember(network.families.findIndex((f) => f.id === family), probability, smooth, drawn?.body, advice, pixels);
  const { name } = network.families.find((f) => f.id === family);
  const unclear = tracker.current?.clear === false ? ", version unclear" : "";
  const about = `${percent(probability)} sure it’s ${withArticle(name)}${unclear}`;
  const waiting = down ? WAITING[down] : ["Ready when you are", "Get into a skill and hold it."];
  settle(time, waiting, same ? [about, advice] : undefined);
}

// Shows the current hold, or `waiting` when there is none. `reading` is what was just seen of
// the hold; without it, as when the athlete is lost for a moment, the last one stays up.
function settle(time, waiting, reading = [$("about").textContent, $("tip").textContent]) {
  const hold = tracker.current;
  const seconds = hold ? time - hold.began : 0;
  const best = hold?.clear ? saved.best(hold.skill) : 0;
  document.documentElement.toggleAttribute("data-holding", Boolean(hold));
  say(...(hold ? [capital(hold.skill), ...reading] : waiting));
  showTime(seconds);
  $("goal").textContent = !hold?.clear ? "" : best ? `Best ${best.toFixed(1)} s` : "First time";
  mover.fill = seconds / (best || FIRST_GOAL);
}

// One box per figure, so the time does not shake as it counts.
function showTime(seconds) {
  const text = seconds.toFixed(1);
  if ($("timer").textContent === text) return;
  $("timer").replaceChildren(...[...text].map((c) => make("span", { textContent: c, className: c === "." ? "point" : "" })));
}

function say(text, about, tip = "") {
  if ($("skill").textContent !== text) $("skill").textContent = text;
  if ($("about").textContent !== about) $("about").textContent = about;
  if ($("tip").textContent !== tip) $("tip").textContent = tip;
}

// Passes what the camera saw on to the drawing.
function follow(person, width, height) {
  if (!person) return;
  const mirror = video.classList.contains("selfie");
  lastSeen = performance.now() / 1000;
  lastRead = person.joints.map(([x, y, c]) => [(mirror ? 1 - x : x) * width, y * height, c]);
  follower.see(lastSeen, lastRead, JOINT_FOUND);
}

// Draws the athlete at every refresh of the screen, however fast the camera is read.
function animate(mine) {
  if (mine !== run) return;
  const time = performance.now() / 1000;
  const lost = time - lastSeen > STAYS;
  if (lost) {
    follower.clear();
    body3d?.clear();
  }
  drawn = follower.step(time);
  const solid = wants3d && body3d;
  $("body").toggleAttribute("hidden", Boolean(solid));
  $("body-3d").toggleAttribute("hidden", !solid);
  if (drawn && solid) {
    // In a mirror his left arm looks like a right arm.
    const sides = video.classList.contains("selfie") ? [...drawn.body.sides].reverse() : drawn.body.sides;
    body3d.show({ ...drawn.body, sides }, mover.fill, lastRead, tracker.current?.family, time);
  } else if (drawn) mover.show(drawn.body, mover.fill, drawn.box);
  for (const id of ["body", "body-3d"]) $(id).classList.toggle("gone", !drawn);
  requestAnimationFrame(() => animate(mine));
}

// Downloads what the 3D body needs. It waits for the camera, which most people came for.
function get3d() {
  loading3d ??= import("./body3d.js")
    .then(async ({ Body3D, loadModel }) => ({ Body3D, model: await loadModel() }))
    .catch((error) => {
      loading3d = null;
      throw error;
    });
  return loading3d;
}

// Switches between the lines and the 3D body. The lines stay up until it is ready, and if it
// can't load.
async function choose3d(on) {
  const say3d = (pressed, text) => {
    $("solid").setAttribute("aria-pressed", pressed);
    $("solid").textContent = text;
  };
  wants3d = on;
  try {
    localStorage.setItem(BODY, on ? "3d" : "lines");
  } catch {} // the choice then lasts until the page is closed
  say3d(on, on && !body3d ? "Loading…" : "3D body");
  if (!on || body3d) return;
  try {
    const { Body3D, model } = await get3d();
    body3d ??= new Body3D($("body-3d"), model);
    if (wants3d) say3d(true, "3D body");
  } catch (error) {
    console.warn("The 3D body didn't load; drawing the lines.", error);
    wants3d = false;
    say3d(false, "3D failed");
  }
}

// Adds a frame to what is known about the current hold. The surest frame is its picture.
function remember(family, probability, smooth, body, advice, pixels) {
  const add = (sums, values) => values.map((v, i) => v + (sums?.[i] ?? 0));
  if (evidence?.hold !== tracker.current) evidence = { hold: tracker.current, frames: 0, total: 0, sure: 0, shapes: [] };
  evidence.family = family;
  evidence.frames++;
  evidence.total += probability;
  evidence.shapes.push(measure(pixels));
  if (advice) evidence.advice = advice;
  evidence.families = add(evidence.families, smooth.family);
  evidence.stages = add(evidence.stages, smooth.stage);
  if (body && probability >= evidence.sure) Object.assign(evidence, { sure: probability, body });
}

// Saves holds the tracker has just finished.
function collect() {
  for (; collected < tracker.finished.length; collected++) {
    const { skill, clear, seconds } = tracker.finished[collected];
    if (!evidence?.body) continue;
    const { families, stages } = models.network;
    const { name, stages: allowed } = families[evidence.family];
    const sums = evidence.stages.map((v, i) => (allowed?.includes(stages[i]) ? v : 0));
    saved.add({
      session, guess: skill, skill, clear, seconds,
      advice: evidence.advice ?? "",
      sure: evidence.total / evidence.frames,
      family: name,
      options: allowed ? likeliest(stages, sums) : likeliest(families.map((f) => f.name), evidence.families),
      body: compact(evidence.body),
      form: summary(evidence.shapes),
    });
  }
}

// ---- Your holds ----

function review() {
  const holds = saved.of(session);
  const real = holds.filter((h) => h.skill !== NOT_A_SKILL);
  const total = Math.round(real.reduce((sum, h) => sum + h.seconds, 0));
  const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  $("total").textContent = holds.length ? `${count(real.length, "hold")}, ${count(total, "second")}` : "No holds this time";
  $("total-about").textContent = holds.length
    ? "A full line means you matched your best."
    : "A hold counts once your feet are off the floor for a second. Check that your whole body is in view.";
  $("detail").hidden = !holds.length;
  $("list").replaceChildren(...holds.map((hold) => {
    const button = make("button", { type: "button" });
    button.addEventListener("click", () => {
      pick(hold, button);
      // On a phone the details are below the list.
      if ($("detail").getBoundingClientRect().top > innerHeight / 2) $("detail").scrollIntoView();
    });
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.classList.add("figure");
    svg.setAttribute("aria-hidden", "true");
    button.append(svg, names(hold),
      make("span", { className: "time", textContent: hold.seconds.toFixed(1) }));
    new Figure(svg).show(hold.body, share(hold));
    const item = make("li");
    item.append(button);
    return item;
  }));
  if (holds.length) pick(holds[0], $("list").querySelector("button"));
}

// The name in the list, which says so when the version was not clear.
function names(hold) {
  const name = make("span", { textContent: capital(hold.skill) });
  if (!hold.clear) name.append(make("small", { textContent: "Version unclear" }));
  return name;
}

const share = (hold) => (hold.skill === NOT_A_SKILL || !hold.clear ? 0 : hold.seconds / saved.best(hold.skill));

const held = new Figure($("held"));

function pick(hold, button) {
  for (const other of $("list").querySelectorAll("button")) {
    other.setAttribute("aria-pressed", other === button);
  }
  const best = saved.best(hold.skill);
  held.show(hold.body, share(hold));
  $("held").setAttribute("aria-label", "Your body during the hold");
  $("held-name").textContent = capital(hold.skill);
  $("held-time").textContent = hold.seconds.toFixed(1);
  $("held-best").textContent =
    hold.skill === NOT_A_SKILL ? "Not counted"
    : !hold.clear ? "The version wasn’t clear, so this isn’t compared with your best."
    : hold.seconds >= best ? "This is your best"
    : `Your best is ${best.toFixed(1)} s`;
  $("sure").textContent = `${percent(hold.sure)} sure it was ${withArticle(hold.family)}`;
  $("options").replaceChildren(...hold.options.map(([name, part]) => {
    const item = make("li");
    item.style.setProperty("--share", percent(part));
    item.append(make("span", { textContent: capital(name) }), make("span", { textContent: percent(part) }));
    return item;
  }));
  $("held-tip").textContent = advise(hold, saved.of(hold.session));
  $("fix-label").textContent = hold.clear ? "Wrong name? Fix it" : "Which version was it?";
  $("fix").value = hold.clear ? hold.skill : "";
  $("fixed").textContent = hold.skill === hold.guess ? "" : `Changed from ${hold.guess}.`;
  $("fix").onchange = () => {
    const kept = saved.rename(hold, $("fix").value);
    const place = [...$("list").querySelectorAll("button")].indexOf(button);
    review(); // a new name can change the bests of the other holds too
    pick(hold, $("list").querySelectorAll("button")[place]);
    if (!kept) $("fixed").textContent = "Changed, but this browser won’t save it after you close the page.";
  };
}

$("fix").append(
  Object.assign(new Option("Choose a name", ""), { disabled: true, hidden: true }),
  ...SKILLS.map(({ name, stages }) => {
    const group = make("optgroup", { label: capital(name) });
    group.append(...stages.map((stage) => new Option(capital(title(stage, name)), title(stage, name))));
    return group;
  }),
  new Option("Not a skill", NOT_A_SKILL),
);

for (const button of document.querySelectorAll(".start")) {
  button.addEventListener("click", () => begin(openCamera));
}
$("stop").addEventListener("click", () => location.replace("#holds"));
$("solid").addEventListener("click", () => choose3d(!wants3d));
$("body-3d").addEventListener("webglcontextlost", () => choose3d(false)); // the graphics chip ran out of room
$("flip").addEventListener("click", () => {
  facing = facing === "environment" ? "user" : "environment";
  begin(openCamera);
});
for (const input of document.querySelectorAll(".file")) {
  input.addEventListener("change", () => {
    const [file] = input.files;
    input.value = "";
    if (file) begin(() => openFile(file));
  });
}
addEventListener("hashchange", route);
route();
