// Notices when the camera is somewhere that hides which version of a skill this is.
//
// Seen from level with the body and side-on, a straddle and closed legs make the same
// picture: the near leg covers the far one. Two signs give that away. Either the pose model
// loses one leg, or it draws both along the same line. The second is also what a full hold
// looks like from the side, so treat it as a tip and not a fault.
// With both feet out of the picture the version cannot be told either.

// Knee and ankle of each leg, and the joints a leg starts from.
const HIPS = [11, 12];
const KNEES = [13, 14];
const ANKLES = [15, 16];
const SHOULDERS = [5, 6];

// Skills with a straddle version, and where to film each from.
const FROM = { pl: "", fl: "", bl: "", oafl: "", hs: "-handstand", flag: "-front" };

const SAME_LINE = 12; // degrees between the legs
const SIDE_ON = 0.3; // width of the shoulders in the picture, in torso lengths
const KNEES_TOUCH = 0.3; // gaps between the knees and the ankles, in torso lengths
const ANKLES_TOUCH = 0.4;

const between = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

// joints: 23 rows of [x, y, confidence], x and y in pixels. family: the skill's id.
// Returns null, or a reason: "feet-missing", "leg-hidden" or "legs-in-line", the last two
// with an ending for skills filmed from somewhere else. It judges a single picture, so
// act on it only when most pictures of the last 1.5 seconds agree.
export function viewProblem(joints, family, found = 0.3) {
  if (!Object.hasOwn(FROM, family)) return null;
  const seen = (i) => joints[i][2] >= found;
  if (!ANKLES.some(seen)) return "feet-missing";
  const whole = [0, 1].map((side) => seen(KNEES[side]) && seen(ANKLES[side]));
  if (whole[0] !== whole[1]) return `leg-hidden${FROM[family]}`;
  // In a human flag one leg is above the other, so legs in line really are together.
  if (!whole[0] || family === "flag" || ![...HIPS, ...SHOULDERS].every(seen)) return null;

  const at = (pair) => pair.map((i) => joints[i]);
  const torso = between(middle(...at(SHOULDERS)), middle(...at(HIPS)));
  const [left, right] = [0, 1].map((side) => {
    const [hip, ankle] = [joints[HIPS[side]], joints[ANKLES[side]]];
    return Math.atan2(ankle[1] - hip[1], ankle[0] - hip[0]);
  });
  const turn = Math.abs(left - right) * (180 / Math.PI);
  // From further round, a straddle would show, so legs in line really are together.
  const inLine =
    between(...at(SHOULDERS)) < SIDE_ON * torso &&
    Math.min(turn, 360 - turn) < SAME_LINE &&
    between(...at(KNEES)) < KNEES_TOUCH * torso &&
    between(...at(ANKLES)) < ANKLES_TOUCH * torso;
  return inLine ? `legs-in-line${FROM[family]}` : null;
}

export const ADVICE = {
  "leg-hidden": "One leg is hidden. Film from your side, a third of the way round to your feet.",
  "leg-hidden-handstand": "One leg is hidden. Film from your side, a third of the way round to your front or back.",
  "leg-hidden-front": "One leg is hidden. Film from straight in front or behind.",
  "legs-in-line": "Legs apart? Film from your side, a third of the way round to your feet.",
  "legs-in-line-handstand": "Legs apart? Film from your side, a third of the way round to your front or back.",
  "feet-missing": "Your feet are out of view. Step back or move the camera.",
};

// Turns single pictures into steady advice: a problem counts once it has been there for most
// of the last `seconds`. The athlete may be lost for a moment in between, so only call
// `clear` when a new video or camera starts.
export class Adviser {
  constructor({ seconds = 1.5, share = 0.6 } = {}) {
    Object.assign(this, { seconds, share });
    this.clear();
  }

  clear() {
    this.recent = [];
  }

  // version: what the app is showing. A named straddle or tuck was read well enough, so only
  // "full" and null (unclear) get advice. Returns "" when there is nothing to say.
  add(time, joints, family, version) {
    const problem = version === null || version === "full" ? viewProblem(joints, family) : null;
    const since = time - (this.recent.at(-1)?.time ?? time);
    if (since < 0 || since > this.seconds) this.clear(); // rewound, or a new hold
    this.recent.push({ time, problem });
    const from = this.recent.findLastIndex((r) => time - r.time >= this.seconds);
    if (from < 0) return ""; // not watched for long enough yet
    this.recent = this.recent.slice(from);
    const seen = (id) => this.recent.filter((r) => r.problem === id).length;
    const id = Object.keys(ADVICE).find((p) => seen(p) >= this.share * this.recent.length);
    return id ? ADVICE[id] : "";
  }
}
