// Judges the shape of a finished hold and picks one thing to tell the athlete.
//
// `measure` turns one picture into a few angles, `summary` boils a whole hold down to a few
// numbers, and `advise` compares those with fixed limits and picks a sentence from tips.js.
//
// One camera can be about 8 degrees out, and it often mistakes one arm for bent when it is
// straight. So a fault only counts when it is large, lasts for most of the hold and, for
// elbows and knees, shows on both sides. Small faults go unmentioned.
import { SKILLS } from "./figure.js";
import { title } from "./skill.js";
import { TIPS } from "./tips.js";
import { ADVICE } from "./view.js";

const SURE = 0.5; // how sure the pose model must be of a joint before it is judged
const SEEN = 0.6; // share of the hold an angle must be seen for
const BENT = 25; // degrees an elbow, knee or hip bends before it is a fault
const TILTED = 20; // degrees the body or legs are off level before it is a fault
// Width of the shoulders in the picture, in torso lengths. Wider than this and the camera is
// too far round to the front or the feet to judge the shape.
const TOO_WIDE = { "L-sit": 0.5, "V-sit": 0.5, handstand: 0.5, planche: 0.6, "front lever": 0.6, "back lever": 0.6 };
const LEVEL = ["planche", "front lever", "back lever", "human flag"];
const STRAIGHT_LEGS = ["full", "straddle"];
// Only a question: legs in line are also what a good full hold looks like.
const QUESTIONS = [ADVICE["legs-in-line"], ADVICE["legs-in-line-handstand"]];

const degrees = (radians) => (radians * 180) / Math.PI;
const middle = (values) => values.reduce((a, b) => a + b, 0) / values.length;
// How far the line from a to b climbs, in degrees. In a picture y grows downwards.
const climb = (a, b) => degrees(Math.atan2(a[1] - b[1], Math.abs(b[0] - a[0])));
// How far a-b-c is from a straight line. Positive when c is above the line from a through b.
function fold(a, b, c) {
  const [ux, uy, vx, vy] = [b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]];
  const angle = degrees(Math.atan2(Math.abs(ux * vy - uy * vx), ux * vx + uy * vy));
  const along = Math.hypot(vx, vy) / (Math.hypot(ux, uy) || 1);
  return c[1] <= b[1] + uy * along ? angle : -angle;
}

// joints: 23 rows of [x, y, confidence], x and y in pixels. What was not clearly seen is left out.
export function measure(joints) {
  const at = (...ids) => (ids.every((i) => joints[i][2] >= SURE) ? ids.map((i) => joints[i]) : null);
  const both = (one, other) => {
    const sides = [at(...one), at(...other)];
    return sides.every(Boolean) ? sides.map((side) => Math.abs(fold(...side))) : null;
  };
  // Down the middle of the body when both sides are in view, or else along the side that is.
  const along = (work, one, other) => {
    const sides = [at(...one), at(...other)].filter(Boolean);
    if (!sides.length) return null;
    return work(...sides[0].map((_, i) => [0, 1].map((k) => middle(sides.map((side) => side[i][k])))));
  };
  const arms = [at(5, 7, 9), at(6, 8, 10)].filter(Boolean).map((arm) => Math.abs(fold(...arm)));
  const elbows = both([5, 7, 9], [6, 8, 10]);
  const knees = both([11, 13, 15], [12, 14, 16]);
  const trunk = at(5, 6, 11, 12);
  const long = trunk && Math.hypot(...[0, 1].map((k) => (trunk[0][k] + trunk[1][k] - trunk[2][k] - trunk[3][k]) / 2));
  const found = {
    elbows: elbows && Math.min(...elbows), // the straighter arm, so both must be bent
    // In a human flag the arm with the lower hand pushes, and it is the one to keep straight.
    lowElbow: elbows && elbows[joints[9][1] > joints[10][1] ? 0 : 1],
    // The more bent of the arms in view. When the two disagree there is no telling which is right.
    anyElbow: arms.length ? Math.max(...arms) : null,
    knees: knees && Math.min(...knees),
    body: along(climb, [5, 11], [6, 12]), // above 0 when the hips are higher than the shoulders
    legs: along(climb, [11, 15], [12, 16]), // above 0 when the feet are higher than the hips
    line: along(fold, [5, 11, 15], [6, 12, 16]), // above 0 when the feet are above the body's line
    width: long && Math.hypot(trunk[0][0] - trunk[1][0], trunk[0][1] - trunk[1][1]) / long,
  };
  return Object.fromEntries(Object.entries(found).filter(([, value]) => value !== null));
}

// { name: [share of the hold it was seen, low, high] } from one measurement per picture. For
// 80% of the time the value was above `low`, and for 80% it was below `high`.
export function summary(frames) {
  const names = new Set(frames.flatMap(Object.keys));
  return Object.fromEntries([...names].map((name) => {
    const values = frames.filter((f) => name in f).map((f) => f[name]).sort((a, b) => a - b);
    const at = (share) => Math.round(values[Math.round(share * (values.length - 1))] * 100) / 100;
    return [name, [Math.round((100 * values.length) / frames.length) / 100, at(0.2), at(0.8)]];
  }));
}

// "tuck planche" is the planche at the stage "tuck".
function parts(skill) {
  for (const { name, stages } of SKILLS) {
    const stage = stages.find((s) => title(s, name) === skill);
    if (stage) return { name, stage };
  }
  return {};
}

// Which fault a hold shows: the name of a tip in tips.js, "unseen" when the camera could not
// tell, or null when nothing stood out.
export function judge({ skill, clear, form }) {
  const { name, stage } = parts(skill);
  if (!TIPS[name]?.elbows) return null; // skills that are not judged
  const seen = (what) => (form?.[what]?.[0] ?? 0) >= SEEN;
  const over = (what, limit) => seen(what) && form[what][1] > limit;
  const under = (what, limit) => seen(what) && form[what][2] < -limit;
  const flag = name === "human flag";
  if (over(flag ? "lowElbow" : "elbows", BENT)) return "elbows";
  if (!clear) return "unseen"; // the rest depends on the version
  // One side of a human flag is not in line with the body, so it takes both to judge it.
  if (flag && !seen("width")) return "unseen";
  if (seen("width") && form.width[1] > TOO_WIDE[name]) return "unseen";
  const arms = flag ? "lowElbow" : "anyElbow";
  const straight = seen(arms) && form[arms][1] <= BENT;
  if (LEVEL.includes(name)) {
    // The planche tip says to lean further, which is only safe on straight arms.
    if (under("body", TILTED)) return name === "planche" && !straight ? "unseen" : "low";
    if (over("body", TILTED)) return "high";
  }
  if (STRAIGHT_LEGS.includes(stage) && over("knees", BENT)) return "knees";
  if (name === "L-sit" && stage === "full" && under("legs", TILTED)) return "legs";
  if (stage === "full" && name !== "L-sit" && name !== "V-sit") {
    if (under("line", BENT)) return "below";
    if (over("line", BENT)) return "above";
  }
  // Nothing stood out, which only means something if the arms and body were in view.
  return straight && seen("body") ? null : "unseen";
}

// What to tell the athlete about `hold`. `holds` are the ones from the same session.
export function advise(hold, holds) {
  const { name, stage } = parts(hold.skill);
  const tips = TIPS[name];
  if (!tips) return ""; // not a skill
  if (tips.note) return tips.note;
  const camera = hold.advice ? `Tip for next time: ${hold.advice}` : "";
  if (!hold.form) return camera;
  const hidden = (h) => h.advice && !QUESTIONS.includes(h.advice);
  const fault = judge(hold);
  // Bent arms were clearly seen, so they come before advice about the camera.
  if (fault === "elbows") return `Tip for next time: ${tips.elbows}`;
  if (hidden(hold)) return camera;
  if (!hold.clear) return camera;
  if (fault === "unseen") return `Your shape wasn’t clear enough to judge. ${tips.camera}`;
  if (fault) return `Tip for next time: ${tips[fault]}`;
  if (camera && stage === "full") return camera;

  const fine = "Nothing stood out from this angle.";
  const next = tips.next[stage];
  if (!next.seconds) return `${fine} ${next.tip}`;
  const good = holds.filter((h) => h.skill === hold.skill && h.seconds >= next.seconds && !hidden(h) && judge(h) === null);
  return good.length >= next.times
    ? `${good.length} steady holds this session. If this has felt easy for a few weeks and nothing hurts: ${next.tip}`
    : `${fine} As a rough guide, coaches look for about ${next.times} holds like this of ${next.seconds} seconds or more before a harder version.`;
}
