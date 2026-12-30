// Draws a body as thick lines from the hands to the toes. The lines fill up from the hands,
// which is how the site shows how far through a hold somebody is.
//
// A body is { sides, head, size }: two lists of points (wrist, elbow, shoulder, hip, knee,
// ankle, toe), the middle of the head, and the body height those points are drawn at. A point
// that is not known is null.

const NAMESPACE = "http://www.w3.org/2000/svg";
const THICK = 0.073; // of body height

// ---- Textbook poses ----

// Lengths in body heights, as in ml/athlete.py.
const TORSO = 0.29;
const ARM = [0.17, 0.15];
const LEG = [0.235, 0.235, 0.085];

// A pose is the direction of every limb seen from the side, in degrees: 0 points right and
// 90 points up. Arms are [upper, fore, length], legs are [thigh, shin, foot, length].
const both = (limb) => [limb, limb];
const straight = (way, length = 1) => [way, way, way - 4, length];

// Legs at each version. `way` is in line with the body and `front` is the turn, 1 or -1,
// that takes the thigh towards the chest.
function legs(stage, way, front, spread = 10) {
  const bent = (hip, shin) => [way + front * hip, way + front * shin, way + front * shin, 1];
  if (stage === "tuck") return both(bent(125, -8));
  if (stage === "advanced tuck") return both(bent(88, 0));
  if (stage === "half lay") return both(bent(3, -86));
  if (stage === "one-leg") return [straight(way), bent(118, -5)];
  if (stage === "straddle") return [straight(way - spread, 0.9), straight(way + spread, 0.9)];
  return both(straight(way));
}

const LEVER = ["tuck", "advanced tuck", "half lay", "one-leg", "straddle", "full"];
const lever = (torso, head, arms, front, spread) => (stage) => ({
  torso, head, headAt: 0.15, arms, legs: legs(stage, torso, front, spread),
});
const only = (pose) => () => pose;

function lSit(stage) {
  const out = [2, 2, 12, 1];
  const tucked = [52, -62, -30, 1];
  return {
    torso: -90, head: 88, headAt: 0.15, arms: both([-94, -94, 1]),
    legs: { full: both(out), "one-leg": [out, tucked], tuck: both(tucked) }[stage],
  };
}

// Every skill the network can name, easiest version first. The names match its own.
export const SKILLS = [
  { name: "front lever", stages: LEVER, pose: lever(0, 180, both([62, 62, 1]), 1) },
  { name: "back lever", stages: LEVER, pose: lever(180, -14, both([128, 128, 1]), 1) },
  { name: "planche", stages: LEVER, pose: lever(3, 172, both([-62, -62, 1]), -1) },
  { name: "human flag", stages: LEVER.filter((s) => s !== "half lay"),
    pose: (stage) => ({ ...lever(0, 180, [[138, 138, 1], [-138, -138, 1]], -1)(stage), headAt: 0.175 }) },
  { name: "handstand", stages: ["tuck", "straddle", "full"],
    pose: (stage) => ({ ...lever(90, -48, both([-90, -90, 1]), 1, 24)(stage), headAt: 0.13 }) },
  { name: "L-sit", stages: ["tuck", "one-leg", "full"], pose: lSit },
  { name: "one-arm front lever", stages: LEVER, pose: lever(0, 180, [[62, 62, 1], [-28, -8, 1]], 1) },
  { name: "one-arm handstand", stages: ["full"], pose: only({
    torso: 90, head: -48, headAt: 0.13, arms: [[-90, -90, 1], [8, 8, 0.95]], legs: both(straight(97)) }) },
  { name: "V-sit", stages: ["full"], pose: only({
    torso: -72, head: 104, headAt: 0.15, arms: both([-100, -100, 1]), legs: both(straight(62)) }) },
  { name: "maltese", stages: ["full"], pose: only({
    torso: 2, head: 172, headAt: 0.15, arms: both([-47, -47, 0.6]), legs: both(straight(1)) }) },
  { name: "iron cross", stages: ["full"], pose: only({
    torso: -90, head: 90, headAt: 0.15, arms: [[178, 178, 1], [2, 2, 1]], legs: both(straight(-90)) }) },
];

export const poseOf = (name, stage = "full") => SKILLS.find((s) => s.name === name).pose(stage);

// The planche with the feet still down, which the app does not count.
export const PLANK = {
  torso: -17.6, head: 166, headAt: 0.15, arms: both([-78, -78, 1]), legs: both([-17.6, -17.6, -84, 1]),
};

// The same pose facing the other way.
export const mirrored = (pose) => ({
  torso: 180 - pose.torso,
  head: 180 - pose.head,
  headAt: pose.headAt,
  arms: pose.arms.map(([a, b, length]) => [180 - a, 180 - b, length]),
  legs: pose.legs.map(([a, b, c, length]) => [180 - a, 180 - b, 180 - c, length]),
});

// Joint positions of a pose. `anchor` is what sits at 0, 0: "shoulder" or "hand".
export function bodyOf(pose, anchor = "shoulder") {
  const step = ([x, y], way, length) => {
    const r = (way * Math.PI) / 180;
    return [x + length * Math.cos(r), y - length * Math.sin(r)];
  };
  const hip = step([0, 0], pose.torso, TORSO);
  const sides = [0, 1].map((side) => {
    const [upper, fore, armLength] = pose.arms[side];
    const elbow = step([0, 0], upper, ARM[0] * armLength);
    const [thigh, shin, foot, legLength] = pose.legs[side];
    const knee = step(hip, thigh, LEG[0] * legLength);
    const ankle = step(knee, shin, LEG[1] * legLength);
    return [step(elbow, fore, ARM[1] * armLength), elbow, [0, 0], hip, knee, ankle, step(ankle, foot, LEG[2])];
  });
  const [dx, dy] = anchor === "hand" ? sides[0][0] : [0, 0];
  const move = ([x, y]) => [x - dx, y - dy];
  return { sides: sides.map((s) => s.map(move)), head: move(step([0, 0], pose.head, pose.headAt)), size: 1 };
}

// ---- Drawing ----

// The box around a body with room for the thickness of the lines: [x, y, width, height].
export function frame(body) {
  const points = [...body.sides.flat(), body.head].filter(Boolean);
  const range = (k) => {
    const values = points.map((p) => p[k]);
    return [Math.min(...values), Math.max(...values)];
  };
  const pad = body.size * THICK * 1.1;
  const [[left, right], [top, bottom]] = [range(0), range(1)];
  return [left - pad, top - pad, right - left + 2 * pad, bottom - top + 2 * pad];
}

const path = (points) => points.map(([x, y]) => `${x.toFixed(4)},${y.toFixed(4)}`).join(" ");

function make(tag, parent, attributes = {}) {
  const element = document.createElementNS(NAMESPACE, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}

const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const part = (a, b, share) => [a[0] + share * (b[0] - a[0]), a[1] + share * (b[1] - a[1])];

// How much of the way from the shoulder to the hip is filled when `fill` of the side is.
function trunk(side, fill) {
  const until = (end) => {
    const points = side.slice(0, end + 1).filter(Boolean);
    return points.slice(1).reduce((sum, p, i) => sum + gap(points[i], p), 0);
  };
  const [shoulder, hip, all] = [until(2), until(3), until(side.length - 1)];
  return Math.min(1, (fill * all - shoulder) / (hip - shoulder || 1));
}

export class Figure {
  constructor(svg) {
    this.svg = svg;
    const layer = (name) => ({
      trunk: make("polygon", svg, { class: name }),
      sides: [0, 1].map(() => make("polyline", svg, { class: name, pathLength: 1 })),
    });
    this.empty = layer("empty");
    this.filled = layer("filled");
    this.neck = make("polyline", svg, { class: "neck" });
    this.head = make("circle", svg, { class: "head" });
  }

  // fill: how much of the line is filled, from 0 to 1. box: the part of the drawing to show.
  show(body, fill = 1, box = frame(body)) {
    this.svg.setAttribute("viewBox", box.map((v) => v.toFixed(4)).join(" "));
    const thick = body.size * THICK;
    this.svg.style.setProperty("--thick", thick);
    const sides = [0, 1].map((i) => (body.sides[i] ?? []).filter(Boolean));
    sides.forEach((side, i) => {
      this.empty.sides[i].setAttribute("points", path(side));
      this.filled.sides[i].setAttribute("points", path(side));
      this.filled.sides[i].style.display = fill > 0 ? "" : "none"; // a round cap would leave a dot
      this.filled.sides[i].setAttribute("stroke-dasharray", `${Math.min(fill, 1)} 2`);
    });

    // The shoulders and hips join the two sides. Holds saved by an older version can lack them.
    const whole = body.sides.length === 2 && body.sides.every((side) => side.length === 7 && side[2] && side[3]);
    const shares = whole ? body.sides.map((side) => trunk(side, fill)) : [0, 0];
    const quad = ([a, b]) => {
      const [[s, h], [t, g]] = body.sides.map((side) => [side[2], side[3]]);
      return path([s, t, part(t, g, b), part(s, h, a)]);
    };
    const reached = Math.min(...shares) >= 0 && fill > 0;
    this.empty.trunk.setAttribute("points", whole ? quad([1, 1]) : "");
    this.filled.trunk.setAttribute("points", whole && reached ? quad(shares) : "");

    const joined = whole && body.head;
    this.neck.setAttribute("points", joined ? path([part(body.sides[0][2], body.sides[1][2], 0.5), body.head]) : "");
    for (const shape of [this.neck, this.head]) shape.classList.toggle("empty", whole ? !reached : fill <= 0);
    this.head.style.display = body.head ? "" : "none";
    if (!body.head) return;
    this.head.setAttribute("cx", body.head[0]);
    this.head.setAttribute("cy", body.head[1]);
    this.head.setAttribute("r", thick * 0.82);
  }
}
