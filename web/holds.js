// Remembers finished holds in this browser, with any names the athlete has corrected.
// Best times are worked out from the holds, so correcting a name also corrects the bests.
//
// A hold is { session, guess, skill, clear, seconds, sure, options, advice, body, form }. `guess` is
// what the network said and `skill` is what the athlete says it was; they start out the same.
// `clear` is false when it could be more than one version: then the skill's plain name does
// not mean the full version, and the hold is nobody's best until the athlete says which it was.

export const NOT_A_SKILL = "not a skill";
const KEY = "calisthenicsai.holds";

const usable = (hold) =>
  hold && typeof hold.skill === "string" && Number.isFinite(hold.seconds) &&
  Array.isArray(hold.options) && Array.isArray(hold.body?.sides);

export class Holds {
  // open: gives the storage to use. Browsers that block storage throw when it is opened.
  constructor(open) {
    this.all = [];
    try {
      this.storage = open();
      const saved = JSON.parse(this.storage.getItem(KEY));
      if (Array.isArray(saved)) this.all = saved.filter(usable);
    } catch (error) {
      console.error(error); // storage is blocked or damaged: start empty
    }
  }

  // Returns false if the browser would not store them. They still last until the page closes.
  save() {
    try {
      this.storage.setItem(KEY, JSON.stringify(this.all));
      return true;
    } catch (error) {
      console.error(error);
      return false;
    }
  }

  add(hold) {
    this.all.push(hold);
    return this.save();
  }

  rename(hold, skill) {
    Object.assign(hold, { skill, clear: true });
    return this.save();
  }

  // The longest hold of a skill in seconds, or 0.
  best(skill) {
    return Math.max(0, ...this.all.filter((h) => h.clear && h.skill === skill).map((h) => h.seconds));
  }

  // The holds of one session, newest first. Without a session, those of the last one.
  of(session = this.all.at(-1)?.session) {
    return this.all.filter((h) => h.session === session).reverse();
  }
}

// The likeliest names from summed probabilities, as [name, share] pairs, best first.
export function likeliest(names, sums, count = 3) {
  const total = sums.reduce((a, b) => a + b, 0) || 1;
  return names
    .map((name, i) => [name, sums[i] / total])
    .sort((a, b) => b[1] - a[1])
    .slice(0, count)
    .filter(([, share]) => share >= 0.01);
}

// A body with its points rounded to thousandths of a body height, which is small to store.
export function compact({ sides, head, size }) {
  const [x0, y0] = sides.flat().find(Boolean);
  const round = (point) =>
    point && [point[0] - x0, point[1] - y0].map((v) => Math.round((1000 * v) / size) / 1000);
  return { sides: sides.map((s) => s.map(round)), head: round(head), size: 1 };
}
