// Finds the athlete's joints in a video frame, with two models run by ONNX Runtime.
//
// YOLO26-pose finds the person. RTMPose then looks closely at that part of the picture and
// finds 23 joints, including the heels and toes. From then on RTMPose follows the athlete
// by itself, and YOLO is only needed again when it loses them.
//
// Pose models are trained mostly on upright people. So the close-up is always turned until
// the athlete's body is upright, which makes a handstand as easy to read as standing.

const FINDER = 640; // YOLO's input is 640 x 640
const MIN_PERSON = 0.25;
const SURE = 0.75; // below this, YOLO also tries a turned copy of the frame

const CROP = { width: 192, height: 256 }; // RTMPose's input
const MEAN = [123.675, 116.28, 103.53];
const SPREAD = [58.395, 57.12, 57.375];
// The 17 COCO joints, then big toes, small toes and heels, left before right.
const JOINTS = [...Array(17).keys(), 20, 21, 22, 23, 24, 25];
const BODY = [5, 6, 11, 12, 13, 14, 15, 16];
const VISIBLE = 0.3;
const LOST = 0.35; // average confidence of the body joints below which the athlete is lost
const PATIENCE = 0.5; // seconds the athlete is lost before the close-up is tried other ways up

function drawing(width, height) {
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  return canvas.getContext("2d", { willReadFrequently: true });
}

const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

export class PoseFinder {
  constructor(ort, finder, reader) {
    Object.assign(this, { ort, finder, reader });
    this.whole = drawing(FINDER, FINDER);
    this.close = drawing(CROP.width, CROP.height);
    this.reset();
  }

  reset() {
    this.view = null; // where the athlete is: centre, height of the crop, angle
    this.turns = 0;
    this.probe = 0;
    this.tilt = 0;
    this.seen = Infinity; // when the athlete was last read
    this.unread = 0; // seconds someone has been in view without their joints being readable
  }

  // Returns { joints, centre }, with joints as 23 rows of [x, y, confidence] and x and y
  // from 0 to 1 across the frame, or null when nobody can be read. time is in seconds.
  async find(source, width, height, time) {
    if (time < this.seen) this.seen = time; // the first frame, or the video was rewound
    let person = this.view && (await this.read(source, width, height, this.view));
    if (!person) {
      this.view = await this.search(source, width, height);
      person = this.view && (await this.read(source, width, height, this.view));
    }
    if (person) this.seen = time;
    this.unread = this.view ? time - this.seen : 0;
    if (this.unread > PATIENCE) {
      // YOLO can misjudge which way up the athlete is, and then the close-up is unreadable.
      // So the next frame starts with it turned: 150, 300, 90... which covers every 30 degrees.
      // Not sooner, because a wrong way up can also give poor joints that are then followed.
      this.tilt = (this.tilt + 150) % 360;
      this.view.angle += (this.tilt * Math.PI) / 180;
    }
    return person;
  }

  // ---- Close-up: RTMPose ----

  async read(source, width, height, view) {
    const { close: c } = this;
    const scale = CROP.height / view.size;
    const cos = Math.cos(view.angle) * scale;
    const sin = Math.sin(view.angle) * scale;
    const [x0, y0] = view.centre;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "#000";
    c.fillRect(0, 0, CROP.width, CROP.height);
    c.setTransform(
      cos, sin, -sin, cos,
      CROP.width / 2 - cos * x0 + sin * y0,
      CROP.height / 2 - sin * x0 - cos * y0,
    );
    c.drawImage(source, 0, 0, width, height);

    const { data } = c.getImageData(0, 0, CROP.width, CROP.height);
    const area = CROP.width * CROP.height;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      for (let k = 0; k < 3; k++) input[i + k * area] = (data[4 * i + k] - MEAN[k]) / SPREAD[k];
    }
    const tensor = new this.ort.Tensor("float32", input, [1, 3, CROP.height, CROP.width]);
    const output = await this.reader.run({ [this.reader.inputNames[0]]: tensor });

    // The model scores every half pixel across and down for each joint. The best-scoring
    // place is the joint, and the score is how sure the model is.
    const across = output.simcc_x;
    const down = output.simcc_y;
    const pixels = JOINTS.map((joint) => {
      const [px, sureX] = highest(across.data, joint * across.dims[2], across.dims[2]);
      const [py, sureY] = highest(down.data, joint * down.dims[2], down.dims[2]);
      const dx = (px / 2 - CROP.width / 2) / (scale * scale);
      const dy = (py / 2 - CROP.height / 2) / (scale * scale);
      return [x0 + cos * dx + sin * dy, y0 - sin * dx + cos * dy, Math.min(sureX, sureY)];
    });

    const sure = BODY.reduce((sum, j) => sum + Math.max(pixels[j][2], 0), 0) / BODY.length;
    if (sure < LOST) return null;
    this.view = frameAround(pixels, view);
    return {
      joints: pixels.map(([x, y, c2]) => [x / width, y / height, Math.max(c2, 0)]),
      centre: view.centre,
    };
  }

  // ---- Whole frame: YOLO ----

  async search(source, width, height) {
    let best = await this.detect(source, width, height, this.turns);
    if (!best || best.score < SURE) {
      this.probe = (this.probe % 3) + 1;
      const turns = (this.turns + this.probe) % 4;
      const other = await this.detect(source, width, height, turns);
      if (other && (!best || other.score > best.score + 0.05)) {
        best = other;
        this.turns = turns;
      }
    }
    return best && frameAround(best.joints, best);
  }

  async detect(source, width, height, turns) {
    const { whole: c } = this;
    const scale = FINDER / Math.max(width, height);
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "rgb(114, 114, 114)"; // the grey padding the model was trained with
    c.fillRect(0, 0, FINDER, FINDER);
    c.translate(FINDER / 2, FINDER / 2);
    c.rotate((turns * Math.PI) / 2);
    c.scale(scale, scale);
    c.drawImage(source, -width / 2, -height / 2, width, height);

    const { data } = c.getImageData(0, 0, FINDER, FINDER);
    const area = FINDER * FINDER;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      for (let k = 0; k < 3; k++) input[i + k * area] = data[4 * i + k] / 255;
    }
    const tensor = new this.ort.Tensor("float32", input, [1, 3, FINDER, FINDER]);
    const output = await this.finder.run({ [this.finder.inputNames[0]]: tensor });
    const { data: out, dims } = output[this.finder.outputNames[0]];

    // One column per candidate: box centre and size, person score, then x, y and
    // confidence for 17 joints. The largest clear person is taken to be the athlete.
    const candidates = dims[2];
    const at = (row, i) => out[row * candidates + i];
    let pick = -1;
    let most = 0;
    for (let i = 0; i < candidates; i++) {
      if (at(4, i) < MIN_PERSON) continue;
      const value = at(4, i) * Math.sqrt(at(2, i) * at(3, i));
      if (value > most) [most, pick] = [value, i];
    }
    if (pick < 0) return null;
    const angle = (-turns * Math.PI) / 2;
    const toFrame = (x, y) => {
      const dx = (x - FINDER / 2) / scale;
      const dy = (y - FINDER / 2) / scale;
      return [
        dx * Math.cos(angle) - dy * Math.sin(angle) + width / 2,
        dx * Math.sin(angle) + dy * Math.cos(angle) + height / 2,
      ];
    };
    const joints = Array.from({ length: 17 }, (_, j) => [
      ...toFrame(at(5 + 3 * j, pick), at(6 + 3 * j, pick)),
      at(7 + 3 * j, pick),
    ]);
    return {
      score: at(4, pick),
      joints,
      centre: toFrame(at(0, pick), at(1, pick)),
      size: (1.25 * Math.max(at(3, pick), at(2, pick) / 0.75)) / scale,
      angle: (turns * Math.PI) / 2,
    };
  }
}

function highest(values, start, length) {
  let best = start;
  for (let i = start + 1; i < start + length; i++) if (values[i] > values[best]) best = i;
  return [best - start, values[best]];
}

// Where to look next: a crop around the visible joints, turned so that the line from the
// hips to the shoulders points straight up. Falls back to the last view if unsure.
export function frameAround(joints, last) {
  const seen = joints.filter((joint) => joint[2] >= VISIBLE);
  if (seen.length < 6) return { centre: last.centre, size: last.size, angle: last.angle };
  let { angle } = last;
  const trunk = [5, 6, 11, 12];
  if (trunk.every((j) => joints[j][2] >= VISIBLE)) {
    const chest = middle(joints[5], joints[6]);
    const hips = middle(joints[11], joints[12]);
    const [x, y] = [chest[0] - hips[0], chest[1] - hips[1]];
    // Seen end-on, the torso is too short to give a direction.
    const span = Math.max(...seen.map((j) => j[1])) - Math.min(...seen.map((j) => j[1]));
    const wide = Math.max(...seen.map((j) => j[0])) - Math.min(...seen.map((j) => j[0]));
    if (Math.hypot(x, y) > 0.1 * Math.max(span, wide)) angle = -Math.atan2(x, -y);
  }
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const turned = seen.map(([x, y]) => [cos * x - sin * y, sin * x + cos * y]);
  const range = (k) => {
    const values = turned.map((p) => p[k]);
    return [Math.min(...values), Math.max(...values)];
  };
  const [left, right] = range(0);
  const [top, bottom] = range(1);
  const [u, v] = [(left + right) / 2, (top + bottom) / 2];
  return {
    centre: [cos * u + sin * v, -sin * u + cos * v],
    size: 1.3 * Math.max(bottom - top, (right - left) / 0.75),
    angle,
  };
}
