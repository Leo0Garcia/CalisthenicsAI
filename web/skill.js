// The skill classifier in the browser: the same steps as ml/features.py and
// ml/app_model.py, written in JavaScript. tests/skill.test.mjs checks they agree.

export const MIN_CONFIDENCE = 0.05;

// joints: 23 rows of [x, y, confidence], x and y from 0 to 1.
// Returns the 69 network inputs: poses centred on the body and scaled to one size.
export function normalise(joints, aspect, minConfidence = MIN_CONFIDENCE) {
  const found = joints.map((joint) => joint[2] >= minConfidence);
  const count = Math.max(found.filter(Boolean).length, 1);
  const points = joints.map(([x, y]) => [x * aspect, -y]);

  let centreX = 0;
  let centreY = 0;
  points.forEach(([x, y], i) => {
    if (found[i]) {
      centreX += x / count;
      centreY += y / count;
    }
  });
  let squares = 0;
  points.forEach(([x, y], i) => {
    if (found[i]) squares += (x - centreX) ** 2 + (y - centreY) ** 2;
  });
  const size = Math.max(Math.sqrt(squares / count), 1e-6);

  return points.flatMap(([x, y], i) =>
    found[i] ? [(x - centreX) / size, (y - centreY) / size, 1] : [0, 0, 0],
  );
}

const sums = ({ weight, bias }, values) =>
  weight.map((row, i) => row.reduce((sum, w, j) => sum + w * values[j], bias[i]));

function softmax(values) {
  const top = Math.max(...values);
  const exp = values.map((v) => Math.exp(v - top));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map((v) => v / total);
}

// Weighted sums with negative values set to 0 between layers (ReLU), then one set of
// probabilities for the family and one for the stage.
export function classify(network, inputs) {
  let values = inputs;
  for (const layer of network.hidden) values = sums(layer, values).map((v) => Math.max(v, 0));
  return {
    family: softmax(sums(network.family, values)),
    stage: softmax(sums(network.stage, values)),
  };
}

// "tuck" + "front lever" reads as "tuck front lever"; a finished skill is just its name.
export const title = (stage, name) => (stage === "full" ? name : `${stage} ${name}`);

const largest = (values) => values.indexOf(Math.max(...values));

// Picks the family, then the likeliest stage that exists for it. A stage is only named once
// it is clearly likelier than the rest: some camera angles hide which one it is, and then
// the skill's plain name is shown. After that it only changes for another clear one.
export class Namer {
  constructor(network, sure = 0.6) {
    Object.assign(this, { network, sure });
    this.family = null;
    this.stage = null;
  }

  likeliest(family) {
    const i = largest(family);
    return { id: this.network.families[i].id, probability: family[i] };
  }

  // satUp: the network may say "sitting", but the hips and feet are measurably off the
  // floor, so its vote for sitting goes to the L-sit.
  name({ family, stage }, satUp = false) {
    if (satUp) {
      const [seat, sit] = ["seat", "lsit"].map((id) =>
        this.network.families.findIndex((f) => f.id === id),
      );
      family = family.map((p, i) => (i === sit ? p + family[seat] : i === seat ? 0 : p));
    }
    const best = this.network.families[largest(family)];
    const allowed = this.network.stages.map((s, i) => (best.stages?.includes(s) ? stage[i] : 0));
    const total = allowed.reduce((a, b) => a + b, 0);
    const pick = best.stages ? this.network.stages[largest(allowed)] : "full";
    const share = total ? Math.max(...allowed) / total : 1;
    if (best.id !== this.family) this.stage = "full";
    if (share >= this.sure) this.stage = pick;
    this.family = best.id;
    return {
      family: best.id,
      skill: ["none", "feet", "seat"].includes(best.id) ? null : title(this.stage, best.name),
      probability: Math.max(...family),
    };
  }
}

// Averages probabilities over the last `seconds`, so one odd frame does not flicker.
export class Smoother {
  constructor(seconds = 0.6) {
    this.seconds = seconds;
    this.recent = [];
  }

  add(time, probabilities) {
    this.recent.push({ time, probabilities });
    this.recent = this.recent.filter((r) => time - r.time <= this.seconds && r.time <= time);
    return probabilities.map(
      (_, i) => this.recent.reduce((sum, r) => sum + r.probabilities[i], 0) / this.recent.length,
    );
  }

  clear() {
    this.recent = [];
  }
}

// Turns a stream of predictions into holds. A hold starts when a skill is likely, and
// ends when it has been unlikely for `gap` seconds, so a brief wobble does not end it.
export class HoldTracker {
  constructor({ start = 0.6, keep = 0.4, gap = 0.5, minimum = 1 } = {}) {
    Object.assign(this, { start, keep, gap, minimum });
    this.current = null;
    this.finished = [];
  }

  // skill is null when nobody is visible or no skill is shown.
  update(time, skill, probability) {
    const hold = this.current;
    if (hold && skill === hold.skill && probability >= this.keep) {
      hold.last = time;
    } else if (skill && probability >= this.start) {
      this.end();
      this.current = { skill, began: time, last: time };
    } else if (hold && time - hold.last > this.gap) {
      this.end();
    }
    return this.current;
  }

  end() {
    const hold = this.current;
    this.current = null;
    if (hold && hold.last - hold.began >= this.minimum) {
      this.finished.push({ skill: hold.skill, seconds: hold.last - hold.began });
    }
  }
}
