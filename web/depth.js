// Works out which way each part of the flat drawing points in 3D, for the 3D body.
//
// One camera cannot see depth, but it leaves signs. A part that looks shorter than it is points
// towards the camera or away from it. How far apart the shoulders look, and on which side the
// face, knees and toes are, tell which way the chest faces.
//
// Directions are [right, up, towards the camera]. The drawing has y pointing down.

const FULL = 0.93; // a part at least this share of its length is taken as flat to the camera
const NARROW = 0.25; // shoulders closer than this share of their width are taken as side-on
const FACE = 0.35; // confidence at which the face is used
// Skills in which the chest faces up (1) or down (-1).
const CHEST = { fl: 1, oafl: 1, pl: -1, mal: -1, bl: -1 };

const plus = (a, b, share = 1) => a.map((v, i) => v + share * b[i]);
const minus = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const cross = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
const size = (a) => Math.hypot(...a);
const unit = (a) => a.map((v) => v / (size(a) || 1));
const middle = (a, b) => plus(a, minus(b, a), 0.5);
const raised = ([x, y]) => [x, -y, 0];

export class Depth {
  // lengths: of the body's parts, in its own units: { torso, arm, fore, thigh, shin, wide }.
  constructor(lengths) {
    this.lengths = lengths;
    this.clear();
  }

  clear() {
    this.scale = null; // how many units of the drawing one unit of the body is
    this.lean = null; // which way the chest seems to face, averaged over a while
    this.turn = null; // the angle it is drawn at: 0 facing the camera, half a turn facing away
  }

  // body: from Follower. joints: as the camera read them, for the face. family: the id of the
  // skill being held, if any. passed: seconds since the last step.
  step(body, joints, family, passed) {
    const { torso, arm, fore, thigh, shin, wide } = this.lengths;
    const ease = (seconds) => 1 - Math.exp(-passed / seconds);
    const sides = body.sides.map((side) => side.map(raised));
    const [neck, hip] = [2, 3].map((i) => middle(sides[0][i], sides[1][i]));

    // Most parts can look short, but none can look long. The third longest is safe from mistakes.
    const shares = sides.flatMap((s) => [
      size(minus(s[1], s[2])) / arm, size(minus(s[0], s[1])) / fore,
      size(minus(s[4], s[3])) / thigh, size(minus(s[5], s[4])) / shin,
    ]);
    const share = [...shares, size(minus(neck, hip)) / torso].sort((a, b) => b - a)[2] || 1;
    this.scale = this.scale ? this.scale + ease(share > this.scale ? 0.3 : 2.5) * (share - this.scale) : share;

    // The direction from one joint to the next. `like` settles between towards and away.
    const way = (from, to, length, like) => {
      const flat = minus(to, from);
      const seen = Math.min(1, size(flat) / this.scale / length / FULL);
      const [x, y] = unit(flat);
      const z = Math.sqrt(1 - seen * seen);
      return unit([x * seen, y * seen, like[2] < 0 ? -z : z]);
    };

    const up = way(hip, neck, torso, [0, 0, 1]);
    // Where his left is when he faces the camera. Pointing straight at it, any way will do.
    const across = Math.hypot(up[0], up[1]) < 0.01 ? [1, 0, 0] : unit([up[1], -up[0], 0]);
    const apart = middle(minus(sides[0][2], sides[1][2]), minus(sides[0][3], sides[1][3]));
    let facing = Math.max(-1, Math.min(1, dot(apart, across) / this.scale / wide));
    if (Math.abs(facing) < NARROW) facing = 0;

    let lean = 4 * (CHEST[family] ?? 0) * across[1];
    const face = (i) => (joints?.[i][2] >= FACE ? raised(joints[i]) : null);
    const [nose, ear] = [face(0), face(3) ?? face(4)];
    if (nose && ear) lean += Math.sign(dot(minus(nose, ear), across));
    for (const s of sides) {
      const toes = dot(unit(minus(s[6], s[5])), across);
      const knee = dot(minus(s[4], middle(s[3], s[5])), across) / this.scale;
      if (Math.abs(toes) > 0.3) lean += 0.6 * toes;
      if (Math.abs(knee) > 0.05 * (thigh + shin)) lean += 0.8 * Math.sign(knee);
    }
    this.lean = this.lean === null ? lean : this.lean + ease(0.5) * (lean - this.lean);
    const goal = Math.atan2((this.lean < 0 ? 1 : -1) * Math.sqrt(1 - facing * facing), facing);
    const left = goal - (this.turn ?? goal);
    this.turn = (this.turn ?? goal) + ease(0.18) * Math.atan2(Math.sin(left), Math.cos(left)); // the short way round

    const out = unit(cross(across, up));
    const side = unit(plus(across.map((v) => v * Math.cos(this.turn)), out, Math.sin(this.turn)));
    const front = cross(side, up);
    const arms = sides.map((s, i) => {
      const upper = way(s[2], s[1], arm, plus(front, side, i ? -0.6 : 0.6));
      return [upper, way(s[1], s[0], fore, upper)];
    });
    const legs = sides.map((s) => {
      const upper = way(s[3], s[4], thigh, plus(front, up, -5));
      return [upper, way(s[4], s[5], shin, upper)];
    });
    return { scale: this.scale, centre: middle(neck, hip), side, up, front, arms, legs };
  }
}
