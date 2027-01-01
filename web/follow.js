// Follows the athlete for the drawing on the live page, so that the body stays in one piece
// and moves smoothly. The drawing only: skills and times come from the joints as they were read.
import { frame } from "./figure.js";

const [SHOULDERS, HIPS] = [[5, 6], [11, 12]];
const ROOTS = [...SHOULDERS, ...HIPS];
// Each other joint and the one it hangs from, nearest to the trunk first.
const HANGS = [[7, 5], [8, 6], [13, 11], [14, 12], [9, 7], [10, 8], [15, 13], [16, 14], [17, 15], [18, 16]];
const FROM = Object.fromEntries(HANGS);
const FACE = [0, 1, 2, 3, 4];
const HEAD = "head";
const SIDES = [
  [9, 7, 5, 11, 13, 15, 17],
  [10, 8, 6, 12, 14, 16, 18],
];

// How sure the camera is of a whole limb, averaged over a while. One picture cannot tell a wrong
// guess at a hidden limb from a poor view of a real one, but over a second they differ.
const [DOUBTED, TRUSTED] = [0.28, 0.34];
const AVERAGE = 0.5; // seconds
const WEAK = 0.2; // a joint of a trusted limb is used down to this confidence
const SETTLE = 0.2; // seconds the trunk must stay in sight before anything is drawn
const RECENT = 0.5; // seconds that a joint out of sight keeps its place on the body
const STEADY = 0.2; // seconds to close most of a small gap, which is mostly noise
const QUICK = 0.06; // the same for a large one, which is the athlete moving
const LARGE = 0.08; // of body height
const VOTE = 0.25; // seconds of readings that are compared with each other
const STRAY = 0.15; // of body height; a reading farther than this from the others is not believed
const VIEW = 0.3; // seconds for the view to follow

const LIMBS = [[7, 9], [8, 10], [13, 15], [14, 16]];
const LIMB = { 7: 0, 9: 0, 8: 1, 10: 1, 13: 2, 15: 2, 17: 2, 14: 3, 16: 3, 18: 3 };

// Where a joint goes until it has been seen: in line with the part from the first of these joints
// to the second, times the third. Arms lie along the trunk, and the legs carry on from it.
const INLINE = {
  7: [5, 11, 0.59], 8: [6, 12, 0.59], 9: [5, 7, 0.88], 10: [6, 8, 0.88],
  13: [5, 11, 0.81], 14: [6, 12, 0.81], 15: [11, 13, 1], 16: [12, 14, 1], 17: [13, 15, 0.36], 18: [14, 16, 0.36],
};

const twin = (i) => (i % 2 ? i + 1 : i - 1);
const plus = (a, b) => [a[0] + b[0], a[1] + b[1]];
const minus = (a, b) => [a[0] - b[0], a[1] - b[1]];
const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const length = ([x, y]) => Math.hypot(x, y);
const towards = (a, b, share) => a.map((v, i) => v + share * (b[i] - v));

// The value with half of the weight on either side of it, so a few stray ones do not move it.
function middling(values, weights) {
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  let left = weights.reduce((a, b) => a + b, 0) / 2;
  return values[order.find((i) => (left -= weights[i]) <= 0) ?? order.at(-1)];
}

export class Follower {
  constructor() {
    this.clear();
  }

  clear() {
    this.reach = {}; // the way from the joint it hangs from to each joint, and when it was seen
    this.votes = []; // recent readings
    this.trunk = null; // since when a shoulder and a hip have been in sight
    this.sure = null; // how sure the camera has been of each limb
    this.looked = null;
    this.aim = {}; // where each joint should be
    this.at = {}; // where each joint is drawn
    this.size = this.box = null;
    this.stepped = null;
  }

  // Takes in what the camera saw. joints: 23 rows of [x, y, confidence] in pixels.
  see(time, read, found) {
    const joints = this.vote(time, read);
    const seen = (i) => joints[i][2] >= found;
    const point = (i) => [joints[i][0], joints[i][1]];
    const aim = {};
    const sure = LIMBS.map((limb) => limb.reduce((sum, i) => sum + joints[i][2], 0) / limb.length);
    const share = 1 - Math.exp(-(time - this.looked) / AVERAGE);
    this.sure = this.sure ? towards(this.sure, sure, share) : sure;
    this.looked = time;
    const trust = (i) => Math.min(1, Math.max(0, (this.sure[LIMB[i]] - DOUBTED) / (TRUSTED - DOUBTED)));
    const usable = (i) => joints[i][2] >= (trust(i) === 1 ? WEAK : found);
    const note = (i, from) => (this.reach[i] = { way: minus(aim[i], aim[from]), time });
    const recent = (i) => this.reach[i] && time - this.reach[i].time <= RECENT;

    for (const i of ROOTS) if (seen(i)) aim[i] = point(i);
    this.trunk = SHOULDERS.some(seen) && HIPS.some(seen) ? this.trunk ?? time : null;
    for (const pair of [SHOULDERS, HIPS]) {
      const [a, b] = pair;
      if (aim[a] && aim[b]) pair.forEach((i) => note(i, twin(i)));
      for (const i of pair) {
        // Hidden behind its twin, which is where it is once the body has turned side-on.
        if (!aim[i] && aim[twin(i)]) aim[i] = recent(i) ? plus(aim[twin(i)], this.reach[i].way) : aim[twin(i)];
      }
    }
    // With both shoulders or both hips out of sight, the trunk moves as one.
    for (const [lost, other] of [[SHOULDERS, HIPS], [HIPS, SHOULDERS]]) {
      if (aim[lost[0]] || !aim[other[0]] || !this.aim[lost[0]] || !this.aim[other[0]]) continue;
      lost.forEach((i, k) => (aim[i] = plus(aim[other[k]], minus(this.aim[i], this.aim[other[k]]))));
    }

    if (!aim[5] || !aim[11]) return; // the drawing stays as it is

    for (const [i, from] of HANGS) {
      const other = twin(i);
      const copy = seen(other) && seen(FROM[other])
        ? plus(aim[from], minus(point(other), point(FROM[other]))) : null;
      if (usable(i)) {
        // A weak reading is often a wrong guess at a limb that is hidden behind the other one,
        // so the more clearly that one is seen, the more this one is drawn alongside it.
        const doubt = copy ? (1 - trust(i)) * trust(other) : 0;
        aim[i] = doubt ? towards(point(i), copy, doubt) : point(i);
        note(i, from);
      } else {
        const kept = this.reach[i] && plus(aim[from], this.reach[i].way);
        const [a, b, share] = INLINE[i];
        const inline = plus(aim[from], minus(aim[b], aim[a]).map((v) => v * share));
        aim[i] = recent(i) && trust(i) ? kept : copy ?? kept ?? inline;
      }
    }

    const neck = middle(aim[5], aim[6]);
    const face = FACE.filter(seen).map(point);
    if (face.length) {
      aim[HEAD] = [0, 1].map((k) => face.reduce((sum, p) => sum + p[k], 0) / face.length);
      this.reach[HEAD] = { way: minus(aim[HEAD], neck), time };
    } else if (this.reach[HEAD]) aim[HEAD] = plus(neck, this.reach[HEAD].way);
    // Until the face has been seen, the head goes in line with the trunk.
    else aim[HEAD] = towards(middle(aim[11], aim[12]), neck, 1.45);
    if (this.aim[5] || time - this.trunk >= SETTLE) this.aim = aim;
  }

  // The camera now and then puts a hand or foot in the wrong place for a reading or two. Such a
  // reading is replaced by the place that the readings around it agree on.
  vote(time, joints) {
    this.votes = this.votes.filter((v) => time - v.time < VOTE);
    this.votes.push({ time, joints });
    return joints.map((joint, i) => {
      const past = this.votes.map((v) => v.joints[i]).filter((j) => j[2] >= WEAK);
      if (!(i in FROM) || joint[2] < WEAK || past.length < 3) return joint;
      const weights = past.map((j) => j[2] ** 2);
      const usual = [0, 1].map((k) => middling(past.map((j) => j[k]), weights));
      return length(minus(joint, usual)) > STRAY * (this.size || Infinity) ? [...usual, joint[2]] : joint;
    });
  }

  // Moves the drawing on to `time`. Returns { body, box }, or null when there is nothing to draw.
  step(time) {
    const passed = this.stepped === null ? Infinity : Math.max(0, time - this.stepped);
    this.stepped = time;
    const share = (seconds) => 1 - Math.exp(-passed / seconds);
    const joints = Object.keys(this.aim);
    if (!joints.length) return null;
    this.at = Object.fromEntries(joints.map((i) => {
      const [from, to] = [this.at[i], this.aim[i]];
      if (!from) return [i, to];
      const far = Math.min(1, length(minus(to, from)) / (LARGE * (this.size || 1)));
      return [i, towards(from, to, share(STEADY + far * (QUICK - STEADY)))];
    }));

    const sides = SIDES.map((side) => side.map((i) => this.at[i]));
    const long = sides.map((side) => side.slice(1).reduce((sum, p, i) => sum + length(minus(p, side[i])), 0));
    const size = Math.max(...long) / 1.16; // wrist to toe is 116% of height
    if (!size) return null;
    this.size = this.size ? this.size + share(VIEW) * (size - this.size) : size;
    const body = { sides, head: this.at[HEAD], size: this.size };
    this.box = this.box ? towards(this.box, frame(body), share(VIEW)) : frame(body);
    return { body, box: this.box };
  }
}
