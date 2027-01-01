// Works out whether the feet and hips are off the floor.
//
// A single picture cannot settle this: an L-sit just off the ground looks almost the same
// as sitting. But the camera stays still, and before a hold the athlete's feet rest on the
// floor in the same spot. So this remembers how low the feet have been at each position
// across the picture, works out where the floor must be, and measures up from there.
//
// Lengths are in body heights, so it works at any distance from the camera.

const SHOULDERS = [5, 6];
const HIPS = [11, 12];
const KNEES = [13, 14];
const WRISTS = [9, 10];
const ANKLES = [15, 16];
// Big toe, small toe and heel of each foot.
const FEET = [
  [17, 19, 21],
  [18, 20, 22],
];

const STEP = 0.5; // seconds; positions are medians over this long, to cancel out jitter
const MEMORY = 90; // seconds a resting spot is remembered
const NEARBY = 0.35; // how far sideways a remembered spot still counts
const SAME_DISTANCE = 0.2; // skip spots where the athlete was nearer or farther by more

// Heights above the floor, in body heights, of joints when that part is resting on it.
const RESTING = { ankles: 0.04, hips: 0.055 };
// Heights that count as clear of it.
const FEET_CLEAR = 0.03;
const HIPS_CLEAR = 0.068;

// Skills done hanging from a bar. The feet are nowhere near the floor, so where they are
// says nothing about it.
const HANGING = ["fl", "oafl", "bl"];

// Seen from the side the shoulders line up. Wider apart than this and the camera is at an
// angle, where the feet of a planche are nearer or farther than the floor seen beside them.
const SIDE_ON = 0.1;

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
};

export class Floor {
  constructor() {
    this.clear();
  }

  clear() {
    this.recent = [];
    this.sizes = [];
    this.spots = [];
    this.stored = -Infinity;
    this.now = null;
  }

  // Call for every frame. joints: 23 rows of [x, y, confidence], x and y in pixels with y
  // growing downwards. Joints below `found` confidence are ignored. family: what the
  // network thinks the athlete is doing.
  watch(time, joints, found, family = "none") {
    if (this.recent.length && time < this.recent.at(-1).time) this.clear(); // video rewound
    this.recent.push({ time, joints: joints.map((j) => (j[2] >= found ? j : null)) });
    this.recent = this.recent.filter((r) => time - r.time <= STEP);

    const joint = (i) => {
      const seen = this.recent.map((r) => r.joints[i]).filter(Boolean);
      if (seen.length * 2 < this.recent.length) return null;
      return [median(seen.map((j) => j[0])), median(seen.map((j) => j[1]))];
    };
    const size = this.bodyHeight(time, joint);
    const [left, right] = SHOULDERS.map(joint);
    const sideOn = !left || !right || Math.abs(left[0] - right[0]) < SIDE_ON * size;
    this.now = size && {
      size,
      sideOn,
      feet: [0, 1].map((side) => this.lowestOfFoot(side, joint, size)),
      hips: HIPS.map(joint),
      hands: WRISTS.map(joint),
    };
    if (!this.now || time - this.stored < STEP) return;
    this.stored = time;
    // Every sighting of a foot gives a level that the floor is at or below, and so do hips
    // known to be resting. The lowest of them is the floor.
    // Feet level with the hips or higher are in the air, whatever the network thinks.
    const lowestHip = Math.max(...this.now.hips.filter(Boolean).map(([, y]) => y));
    const under = this.now.feet.filter((foot) => foot?.[1] > lowestHip);
    if (!HANGING.includes(family)) this.remember(under, 0, time);
    if (family === "seat") this.remember(this.now.hips, RESTING.hips, time);
    this.spots = this.spots.filter((s) => time - s.time < MEMORY);
  }

  // The lowest visible point of a foot. If only the ankle is visible, the sole is taken to
  // be just below it.
  lowestOfFoot(side, joint, size) {
    const points = FEET[side].map(joint).filter(Boolean);
    if (points.length) return points.reduce((low, p) => (p[1] > low[1] ? p : low));
    const ankle = joint(ANKLES[side]);
    return ankle && [ankle[0], ankle[1] + RESTING.ankles * size];
  }

  // Body height in pixels, from the longest view of the torso and legs in the last few
  // seconds. Limbs pointing at the camera look short, so the longest view is the truest.
  bodyHeight(time, joint) {
    const sides = [0, 1].map((side) => {
      const chain = [SHOULDERS, HIPS, KNEES, ANKLES].map((pair) => joint(pair[side]));
      if (chain.includes(null)) return 0;
      const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      return gap(chain[0], chain[1]) + gap(chain[1], chain[2]) + gap(chain[2], chain[3]);
    });
    const height = Math.max(...sides) / 0.76; // shoulder to ankle is 76% of height
    if (height > 0) this.sizes.push({ time, height });
    this.sizes = this.sizes.filter((s) => time - s.time < 5);
    if (!this.sizes.length) return null;
    const sorted = this.sizes.map((s) => s.height).sort((a, b) => a - b);
    return sorted[Math.floor(0.9 * (sorted.length - 1))];
  }

  remember(places, resting, time) {
    const { size } = this.now;
    for (const place of places) {
      if (place) this.spots.push({ time, x: place[0], y: place[1] + resting * size, size });
    }
  }

  // Height of the lower foot or hip above the floor, or null if no floor has been seen
  // `within` that many body heights to the side.
  height(part, within = NEARBY) {
    if (!this.now) return null;
    const { size } = this.now;
    const heights = this.now[part].filter(Boolean).map(([x, y]) => {
      const near = this.spots
        .filter((s) => Math.abs(s.x - x) < within * size)
        .filter((s) => Math.abs(s.size / size - 1) < SAME_DISTANCE)
        .map((s) => s.y);
      return near.length ? (Math.max(...near) - y) / size : null;
    });
    const known = heights.filter((h) => h !== null);
    return known.length ? Math.min(...known) : null;
  }

  // True when the hips and feet have both been measured and are clear of the floor. An
  // L-sit looks so like sitting that this overrules the network.
  satUp() {
    return this.height("feet") > FEET_CLEAR && this.height("hips") > HIPS_CLEAR;
  }

  // True when both feet are higher than the hands. The hands are on the floor or on
  // something standing on it, so the feet must be off it, even if no floor has been seen.
  // Only side-on, since from an angle whatever is farther away looks higher.
  feetAboveHands() {
    if (!this.now?.sideOn) return false;
    const { feet, hands, size } = this.now;
    if (!hands.some(Boolean) || !feet.some(Boolean)) return false;
    const lowest = (places) => Math.max(...places.filter(Boolean).map(([, y]) => y));
    return (lowest(hands) - lowest(feet)) / size > FEET_CLEAR;
  }

  // What is still on the floor: "feet", "hips", or null when nothing is.
  touching(family) {
    if (family === "feet") return "feet";
    if (family === "seat") return "hips";
    const below = (part, level, within) => {
      if (part === "feet" && this.feetAboveHands()) return false;
      const height = this.height(part, within);
      return height !== null && height < level;
    };
    if (["lsit", "vsit"].includes(family)) {
      if (below("feet", FEET_CLEAR)) return "feet";
      return below("hips", HIPS_CLEAR) ? "hips" : null;
    }
    if (["pl", "mal", "fl", "oafl", "bl", "flag"].includes(family)) {
      // A lever or flag swings the feet over a stretch where no foot has stood, and where the
      // raised feet of an earlier hold may be the only sighting. So use the lowest floor seen
      // anywhere. The camera is side-on, so the floor is level across the picture.
      const within = ["pl", "mal"].includes(family) ? NEARBY : Infinity;
      return this.now?.sideOn && below("feet", FEET_CLEAR, within) ? "feet" : null;
    }
    return null;
  }
}
