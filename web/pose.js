// Finds the athlete's 17 joints in a video frame with YOLO26-pose, run by ONNX Runtime.

const SIZE = 640; // the model's input is 640 x 640
const MIN_PERSON = 0.25;
const SURE = 0.75; // below this, a rotated copy of the frame is tried as well

export class PoseFinder {
  constructor(ort, session) {
    this.ort = ort;
    this.session = session;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = SIZE;
    this.context = this.canvas.getContext("2d", { willReadFrequently: true });
    this.turns = 0; // quarter turns applied before looking for a person
    this.probe = 0;
    this.previous = null;
  }

  // Pose models are trained mostly on upright people and can miss someone who is upside
  // down or lying flat. When the current angle gives a weak result, one other angle is
  // tried per frame, and the finder switches to whichever sees the athlete best.
  async find(source, width, height) {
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
    this.previous = best;
    return best;
  }

  async detect(source, width, height, turns) {
    const { context: c } = this;
    const scale = SIZE / Math.max(width, height);
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "rgb(114, 114, 114)"; // the grey padding the model was trained with
    c.fillRect(0, 0, SIZE, SIZE);
    c.translate(SIZE / 2, SIZE / 2);
    c.rotate((turns * Math.PI) / 2);
    c.scale(scale, scale);
    c.drawImage(source, -width / 2, -height / 2, width, height);

    const { data } = c.getImageData(0, 0, SIZE, SIZE);
    const area = SIZE * SIZE;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      input[i] = data[4 * i] / 255;
      input[i + area] = data[4 * i + 1] / 255;
      input[i + 2 * area] = data[4 * i + 2] / 255;
    }
    const tensor = new this.ort.Tensor("float32", input, [1, 3, SIZE, SIZE]);
    const output = await this.session.run({ [this.session.inputNames[0]]: tensor });
    const result = output[this.session.outputNames[0]];
    return this.decode(result.data, result.dims[2], width, height, scale, turns);
  }

  // The output has one column per candidate: box centre and size, person score, then
  // x, y and confidence for each of the 17 joints.
  decode(out, candidates, width, height, scale, turns) {
    const at = (row, i) => out[row * candidates + i];
    let pick = -1;
    let most = 0;
    for (let i = 0; i < candidates; i++) {
      const score = at(4, i);
      if (score < MIN_PERSON) continue;
      const [x, y] = toFrame(at(0, i), at(1, i), width, height, scale, turns);
      // Prefer large people, and whoever was being followed in the previous frame.
      let value = score * Math.sqrt(at(2, i) * at(3, i));
      if (this.previous) {
        const [px, py] = this.previous.centre;
        value *= Math.hypot((x - px) * width, (y - py) * height) * scale < 80 ? 2 : 1;
      }
      if (value > most) {
        most = value;
        pick = i;
      }
    }
    if (pick < 0) return null;
    const joints = [];
    for (let j = 0; j < 17; j++) {
      const [x, y] = toFrame(at(5 + 3 * j, pick), at(6 + 3 * j, pick), width, height, scale, turns);
      joints.push([x, y, at(7 + 3 * j, pick)]);
    }
    const centre = toFrame(at(0, pick), at(1, pick), width, height, scale, turns);
    return { score: at(4, pick), joints, centre };
  }
}

// From model input pixels back to 0-1 positions in the original frame.
function toFrame(x, y, width, height, scale, turns) {
  const angle = (-turns * Math.PI) / 2;
  const dx = (x - SIZE / 2) / scale;
  const dy = (y - SIZE / 2) / scale;
  return [
    (dx * Math.cos(angle) - dy * Math.sin(angle)) / width + 0.5,
    (dx * Math.sin(angle) + dy * Math.cos(angle)) / height + 0.5,
  ];
}
