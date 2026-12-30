// The home page: an athlete to try the idea on, and the skills the network knows.
import { bodyOf, mirrored, PLANK, poseOf, SKILLS } from "./figure.js";
import { title } from "./skill.js";

const still = matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);
const capital = (text) => text[0].toUpperCase() + text.slice(1);

// ---- The athlete: flat shapes laid over the joints, in body heights ----

const NEAR = { skin: "#a9653f", gap: "#74401f", shorts: "#ffc42e", shoe: "#fffdf4" };
const FAR = { skin: "#86492c", gap: "#5c2f1a", shorts: "#dd9a10", shoe: "#d5dedb" };
const [TOP, HAIR] = ["#24393c", "#2b1d18"];

const n = (v) => v.toFixed(4);
const at = ([x, y], degrees, length) => {
  const r = (degrees * Math.PI) / 180;
  return [x + length * Math.cos(r), y - length * Math.sin(r)];
};
const way = (a, b) => (Math.atan2(a[1] - b[1], b[0] - a[0]) * 180) / Math.PI;
const mid = (a, b, t) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
const dot = ([x, y], r, fill) => `<circle cx="${n(x)}" cy="${n(y)}" r="${r}" fill="${fill}"/>`;

// A limb that narrows from ra to rb. `flat` leaves the far end cut straight, like a hem.
function limb(a, b, ra, rb, fill, flat = false) {
  const w = way(a, b);
  const corners = [at(a, w + 90, ra), at(b, w + 90, rb), at(b, w - 90, rb), at(a, w - 90, ra)];
  return `<path fill="${fill}" d="M${corners.map((p) => p.map(n).join(" ")).join("L")}Z"/>` +
    dot(a, ra, fill) + (flat ? "" : dot(b, rb, fill));
}

// Four fingers wrapped round a tube.
function fist([x, y], grip, turned, c) {
  const fingers = [-1.5, -0.5, 0.5, 1.5].map((i) =>
    `<rect x="${n(i * 0.021 - 0.0095)}" y="${n(-grip / 2 - 0.008)}" width=".019" height="${n(grip + 0.012)}" rx=".009"/>`);
  return `<g fill="${c.skin}" transform="translate(${n(x)} ${n(y)}) rotate(${turned})"><rect x="-.04" y="${n(-grip / 2 - 0.003)}" width=".08" height="${n(grip)}" rx=".012" fill="${c.gap}"/>${fingers.join("")}</g>`;
}

// front: the side of the body the chest is on, 1 or -1 as in figure.js, or 0 facing us.
// grip: how thick the tube in the hands is. 0 puts flat hands on the floor.
// free: this athlete's second hand holds nothing.
function athlete(pose, { front, grip = 0.1, turned = 0, free = false, look = 0 }) {
  const { sides, head } = bodyOf(pose, "hand");
  const [near, far] = sides.map((s) => s.map((p) => [...p]));
  const [shoulder, hip] = [near[2], near[3]];
  if (front) {
    // Set the far side a little apart, so there are two arms and two legs to see.
    far[4][1] -= 0.014; far[5][1] -= 0.014; far[6][1] -= 0.014;
    if (!free) { far[0][0] -= 0.05; far[1][0] -= 0.03; }
  }
  const chest = front ? 0.07 : 0.088;

  const arm = (p, c, holds) =>
    limb(p[2], p[1], 0.043, 0.032, c.skin) + limb(p[1], p[0], 0.033, 0.023, c.skin) +
    (!holds ? dot(p[0], 0.028, c.skin)
      : grip ? fist(p[0], grip, turned, c)
      : limb([p[0][0], -0.02], [p[0][0] - 0.05, -0.014], 0.02, 0.014, c.skin));
  const leg = (p, c) => {
    const foot = way(p[5], p[6]);
    const sole = (q, out) => at(q, foot - front * 90, out);
    return limb(p[3], p[4], 0.055, 0.042, c.skin) + limb(p[4], p[5], 0.043, 0.026, c.skin) +
      (front ? limb(sole(p[5], 0.012), sole(p[6], 0.007), 0.027, 0.021, TOP) : "") +
      limb(p[5], p[6], 0.029, 0.02, c.shoe) +
      limb(p[3], mid(p[3], p[4], 0.62), 0.062, 0.056, c.shorts, true);
  };

  const up = way(shoulder, head) + look;
  const face = up - front * 90;
  const hair = up + front * 48;
  const half = front ? 98 : 78;
  const [h0, h1] = [at(head, hair - half, 0.068), at(head, hair + half, 0.068)];
  const skull =
    limb(shoulder, head, 0.036, 0.034, FAR.skin) + dot(head, 0.064, NEAR.skin) +
    (front ? dot(at(head, face, 0.062), 0.013, NEAR.skin) : "") +
    `<path fill="${HAIR}" d="M${h0.map(n).join(" ")}A.068 .068 0 ${half > 90 ? 1 : 0} 0 ${h1.map(n).join(" ")}Z"/>` +
    (front ? dot(at(head, face, 0.004), 0.015, FAR.skin) : "");

  return arm(far, front ? FAR : NEAR, !free) + leg(far, FAR) + skull +
    limb(shoulder, hip, chest, 0.058, TOP) + leg(near, NEAR) + arm(near, NEAR, true);
}

// ---- Moving from one pose to another ----

const HANG = {
  torso: -87, head: 88, headAt: 0.15, arms: [[88, 90, 1], [88, 90, 1]],
  legs: [[-84, -98, -62, 1], [-88, -104, -66, 1]],
};

// Straight blends of the angles as written, so a leg swings up in front and not behind.
const mix = (a, b, t) => {
  const v = (x, y) => (Array.isArray(x) ? x.map((e, i) => v(e, y[i])) : x + t * (y - x));
  return Object.fromEntries(Object.keys(a).map((k) => [k, v(a[k], b[k])]));
};
// The whole body tipped about the hands, for the strain of a long hold.
const tipped = (p, by) => ({
  ...p, torso: p.torso + by, head: p.head + by / 2,
  legs: p.legs.map(([a, b, c, l]) => [a + by, b + by, c + by, l]),
});
// How far along a spring is. Lifting settles quickly, letting go swings.
const spring = (t, [damping, speed]) =>
  1 - Math.exp(-damping * t) * (Math.cos(speed * t) + (damping / speed) * Math.sin(speed * t));
const LIFT = [9, 7];
const DROP = [3, 8];

class Mover {
  constructor(group, pose, look) {
    Object.assign(this, { group, pose, look, strain: 0 });
    this.draw();
  }

  draw() {
    this.group.innerHTML = athlete(this.pose, this.look);
  }

  to(target, how = LIFT, front = this.look.front) {
    cancelAnimationFrame(this.frame);
    const from = this.pose;
    const was = this.look.front;
    const began = performance.now();
    const step = (now) => {
      const t = Math.max(0, now - began) / 1000;
      const done = still.matches || t > 2.2;
      const share = done ? 1 : spring(t, how);
      this.pose = mix(from, target, share);
      this.look.front = share > 0.4 ? front : was;
      const shake = still.matches ? 0 : this.strain * (Math.sin(now / 27) * 0.4 + Math.sin(now / 210) * 0.7);
      const steady = this.pose;
      if (shake) this.pose = tipped(steady, shake);
      this.draw();
      this.pose = steady;
      if (!done || (this.strain && !still.matches)) this.frame = requestAnimationFrame(step);
    };
    step(began);
  }
}

// ---- The challenge ----

const VERSIONS = ["tuck", "advanced tuck", "straddle", "full"];
const OPENS = [0, 2, 4, 6.5]; // seconds of pressing until each version
// Both are drawn with the legs to the right, clear of the clock.
const ROUNDS = [
  { name: "front lever", front: 1, pose: (v) => poseOf("front lever", v) },
  { name: "back lever", front: -1, pose: (v) => mirrored(poseOf("back lever", v)) },
];

const svg = $("athlete");
svg.innerHTML = '<g></g><g class="puff"></g>';
const [figure, puff] = svg.children;
const mover = new Mover(figure, HANG, { front: 1 });
const marks = [...document.querySelectorAll(".marks span")];
const mat = $("mat");

let hold = null; // { began, round, example, version }
let rounds = 0;
let ticking, stopping;

const time = (seconds) => (seconds < 99.95 ? seconds.toFixed(1) : String(Math.floor(seconds)));

function showTime(seconds) {
  const text = time(Math.floor(seconds * 10) / 10);
  if ($("clock").dataset.text === text) return;
  $("clock").dataset.text = text;
  $("clock").innerHTML = [...text].map((c) => `<span class="${c === "." ? "point" : "digit"}" data-digit="${c}">${c}</span>`).join("");
}

function say(skill, note, aloud = `${skill}. ${note}`) {
  $("demo-skill").textContent = skill;
  $("note").textContent = note;
  $("said").textContent = aloud;
}

const fill = (seconds) => marks.forEach((mark, i) => {
  const share = (seconds - OPENS[i]) / ((OPENS[i + 1] ?? OPENS[i] + 0.01) - OPENS[i]);
  mark.style.setProperty("--done", Math.min(1, Math.max(0, share)));
});

function tick() {
  const seconds = (performance.now() - hold.began) / 1000;
  const version = OPENS.findLastIndex((from) => seconds >= from);
  showTime(seconds);
  fill(seconds);
  mover.strain = Math.min(1, seconds / 8);
  if (version !== hold.version) {
    hold.version = version;
    mover.to(hold.round.pose(VERSIONS[version]), LIFT, hold.round.front);
    say(capital(title(VERSIONS[version], hold.round.name)),
      hold.example ? "An example, playing by itself." : version < 3 ? "Keep pressing for a harder version." : "That’s the full version. Hold on.",
      hold.example ? "" : undefined);
  }
  ticking = requestAnimationFrame(tick);
}

function start(example = false) {
  if (hold) stop();
  clearTimeout(stopping);
  hold = { began: performance.now(), round: ROUNDS[rounds++ % ROUNDS.length], example, version: -1 };
  mat.classList.toggle("down", !example);
  if (!still.matches) {
    puff.innerHTML = [[-40, -9], [-22, -15], [0, -17], [20, -13], [36, -6]].map(([x, y], i) =>
      `<circle cx="-.04" r="${0.014 + 0.006 * (i % 3)}" style="--x:${x / 180}px;--y:${y / 110}px"/>`).join("");
  }
  tick();
}

function stop() {
  if (!hold) return;
  cancelAnimationFrame(ticking);
  clearTimeout(stopping);
  const { began, round, example, version } = hold;
  const seconds = (performance.now() - began) / 1000;
  hold = null;
  mover.strain = 0;
  mover.to(HANG, DROP, 1);
  mat.classList.remove("down");
  showTime(seconds);
  const name = capital(title(VERSIONS[version], round.name));
  if (example) return say(name, "That was an example. Press and hold to set your own time.", "");
  if (seconds < 1) return say("Too short to count", "A hold counts once it lasts one second.");
  const parts = OPENS.slice(0, version + 1).map((from, i) =>
    `${VERSIONS[i]} ${time(Math.min(seconds, OPENS[i + 1] ?? Infinity) - from)}`);
  say(name, `Your demo time. ${capital(parts.join(", "))}.`,
    `Let go after ${time(seconds)} seconds. ${capital(parts.join(", "))}.`);
}

function playExample(seconds) {
  start(true);
  stopping = setTimeout(stop, seconds * 1000);
}

let finger = null; // the pointer that is pressing
mat.addEventListener("pointerdown", (event) => {
  if (event.button || finger !== null) return;
  finger = event.pointerId;
  start();
});
const letGo = (event) => {
  if (event.pointerId !== finger) return;
  finger = null;
  stop();
};
for (const type of ["pointerup", "pointerleave", "pointercancel"]) mat.addEventListener(type, letGo);
// A finger that slides off still reports to the button it began on, so it never "leaves".
mat.addEventListener("pointermove", (event) => {
  const { left, right, top, bottom } = mat.getBoundingClientRect();
  const { clientX: x, clientY: y } = event;
  if (x < left || x > right || y < top || y > bottom) letGo(event);
});
mat.addEventListener("contextmenu", (event) => event.preventDefault());

const isPress = (event) => event.key === " " || event.key === "Enter";
let key = null; // the key that is pressing
mat.addEventListener("keydown", (event) => {
  if (!isPress(event)) return;
  event.preventDefault();
  if (event.repeat || key || finger !== null) return;
  key = event.key;
  start();
});
mat.addEventListener("keyup", (event) => {
  if (!isPress(event)) return;
  event.preventDefault();
  if (event.key !== key) return;
  key = null;
  stop();
});
// Screen readers click without a press to hold, so a click with neither plays a short hold.
mat.addEventListener("click", (event) => {
  if (event.detail === 0) playExample(5);
});

const abandon = () => {
  if (finger === null && key === null) return;
  finger = key = null;
  stop();
};
mat.addEventListener("blur", abandon);
addEventListener("blur", abandon);
document.addEventListener("visibilitychange", () => document.hidden && (abandon(), stop()));

if (still.matches) {
  // One complete picture: held, named and timed.
  mover.to(ROUNDS[0].pose("advanced tuck"));
  showTime(3.4);
  fill(3.4);
  say("Advanced tuck front lever", "An example. Press and hold to set your own time.", "");
} else {
  showTime(0);
  setTimeout(() => rounds || playExample(5.2), 700);
}

// ---- The rig ----

const FRONT = { planche: -1, maltese: -1, "human flag": 0, "one-arm handstand": 0, "iron cross": 0 };
const RIGS = {
  hanging: { top: -0.05, bottom: 0.64, skills: { "front lever": "full", "back lever": "straddle", "one-arm front lever": "advanced tuck" } },
  low: { top: -0.68, bottom: 0.05, skills: { planche: "straddle", "L-sit": "full", "V-sit": "full", maltese: "full" } },
  tall: { top: -1.27, bottom: 0.05, skills: { "iron cross": "full", handstand: "straddle", "one-arm handstand": "full", "human flag": "straddle" } },
};
const TUBE = 0.1; // the thickness of a tube on the rig, as in style.css

for (const [id, { top, bottom, skills }] of Object.entries(RIGS)) {
  for (const [name, first] of Object.entries(skills)) {
    const { stages } = SKILLS.find((s) => s.name === name);
    const flag = name === "human flag";
    const cross = name === "iron cross";
    const pose = (stage) => (flag ? { ...mirrored(poseOf(name, stage)), headAt: 0.125 } : poseOf(name, stage));
    const look = {
      front: FRONT[name] ?? 1, grip: cross ? 0.05 : TUBE, turned: flag ? 90 : 0,
      free: name.startsWith("one-arm"), look: FRONT[name] === -1 ? -40 : 0,
    };

    // Wide enough for every version, so nothing jumps when it changes.
    const across = stages.flatMap((s) => {
      const { sides, head } = bodyOf(pose(s), "hand");
      return [...sides.flat(), head].map((p) => p[0]);
    });
    const left = Math.min(...across) - (look.front && !look.free ? 0.13 : 0.08);
    const right = flag ? TUBE / 2 : Math.max(...across) + 0.08;

    const item = document.createElement("li");
    item.className = flag ? "flag" : cross ? "cross" : "";
    const several = stages.length > 1;
    const box = document.createElement(several ? "button" : "div");
    if (several) box.type = "button";
    // The flag's upper hand and the cross's rings sit above the tube they are drawn from.
    const lift = flag ? -0.62 : cross ? -0.95 : 0;
    box.innerHTML = `<svg viewBox="${n(left)} ${top - lift} ${n(right - left)} ${n(bottom - top)}" style="width:calc(${n(right - left)} * var(--h))" aria-hidden="true">
      ${cross ? [0, 1].map((i) => bodyOf(pose("full"), "hand").sides[i][0][0]).map((x) =>
        `<path d="M${n(x)} ${top - lift}V-.03" stroke="#24393c" stroke-width=".016"/><circle cx="${n(x)}" cy=".045" r=".062" fill="none" stroke="#fffdf4" stroke-width=".024"/>`).join("") : ""}
      <g></g></svg><span class="text"><span class="label"></span><span class="versions"></span></span>`;
    item.append(box);
    $(id).append(item);

    let i = stages.indexOf(first);
    const label = () => {
      box.querySelector(".label").textContent = capital(title(stages[i], name));
      box.querySelector(".versions").textContent = several ? `Version ${i + 1} of ${stages.length}` : "";
    };
    label();
    const rigged = new Mover(box.querySelector("g"), pose(stages[i]), look);
    if (several) {
      box.addEventListener("click", () => {
        i = (i + 1) % stages.length;
        label();
        rigged.to(pose(stages[i]));
      });
    }
  }
}

// ---- Feet on the floor and off it ----

for (const [id, pose] of [["down", PLANK], ["up", poseOf("planche", "straddle")]]) {
  $(id).setAttribute("viewBox", "-0.45 -0.6 1.45 0.6");
  $(id).innerHTML = athlete(pose, { front: -1, grip: 0, look: -40 });
}
