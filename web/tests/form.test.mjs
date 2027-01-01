import assert from "node:assert/strict";
import test from "node:test";

import { SKILLS } from "../figure.js";
import { advise, judge, measure, summary } from "../form.js";
import { title } from "../skill.js";
import { TIPS } from "../tips.js";
import { ADVICE, viewProblem } from "../view.js";

// A side-on body in a level hold facing down, hands on the floor. Bends are in degrees.
function body({ bend = 0, otherBend = bend, knees = 0, hips = 0, sure = 0.9 } = {}) {
  const joints = Array.from({ length: 23 }, () => [0, 0, sure]);
  const step = ([x, y], angle, length) => {
    const r = (angle * Math.PI) / 180;
    return [x + length * Math.cos(r), y + length * Math.sin(r), sure];
  };
  for (const side of [0, 1]) {
    const arm = side ? otherBend : bend;
    joints[5 + side] = [300 + 10 * side, 200, sure];
    joints[7 + side] = step(joints[5 + side], 80, 90);
    joints[9 + side] = step(joints[7 + side], 80 + arm, 90);
    joints[11 + side] = step(joints[5 + side], hips, 150); // hips lower than the shoulders
    joints[13 + side] = step(joints[11 + side], hips, 120);
    joints[15 + side] = step(joints[13 + side], hips + knees, 120);
  }
  return joints;
}
const held = (shape = {}, more = {}) => ({
  skill: "planche", clear: true, seconds: 5, advice: "",
  form: summary(Array(10).fill(measure(body(shape)))), ...more,
});

test("a straight, level hold has nothing to correct", () => {
  assert.equal(judge(held()), null);
  assert.match(advise(held(), [held()]), /^Nothing stood out from this angle/);
});

test("only large faults are mentioned", () => {
  assert.equal(judge(held({ bend: 40 })), "elbows");
  assert.equal(judge(held({ bend: 20 })), null);
  assert.equal(judge(held({ knees: 40 })), "knees");
  assert.equal(judge(held({ hips: 35 })), "low");
  assert.equal(judge(held({ hips: 10 })), null);
  assert.equal(judge(held({ hips: -35 })), "high");
});

test("one arm that looks bent is not called a fault, or a good hold", () => {
  assert.equal(judge(held({ bend: 40, otherBend: 5 })), "unseen");
});

test("a fault has to last for most of the hold", () => {
  const frames = Array.from({ length: 10 }, (_, i) => measure(body({ bend: i < 5 ? 40 : 0 })));
  assert.notEqual(judge({ ...held(), form: summary(frames) }), "elbows");
});

test("joints the camera barely saw are never judged", () => {
  const hold = held({ bend: 60, sure: 0.3 });
  assert.equal(judge(hold), "unseen");
  assert.match(advise(hold, [hold]), /wasn’t clear enough to judge\. Film/);
});

test("a camera too far round to the feet is asked to move", () => {
  const joints = body();
  joints[6][1] += 120; // shoulders almost as wide as the torso is long
  assert.equal(judge({ ...held(), form: summary([measure(joints)]) }), "unseen");
});

test("bent knees are fine in a tuck", () => {
  assert.equal(judge(held({ knees: 90 }, { skill: "tuck planche" })), null);
});

test("bent arms come before the camera tip, which comes before everything else", () => {
  const advice = "One leg is hidden.";
  assert.equal(advise(held({ bend: 40 }, { advice }), []), `Tip for next time: ${TIPS.planche.elbows}`);
  assert.equal(advise(held({ hips: 35 }, { advice }), []), `Tip for next time: ${advice}`);
});

test("with the version unclear only bent arms are mentioned", () => {
  assert.equal(advise(held({ bend: 40 }, { clear: false }), []), `Tip for next time: ${TIPS.planche.elbows}`);
  assert.equal(advise(held({ hips: 35 }, { clear: false }), []), "");
});

test("a harder version is suggested only after enough steady holds this session", () => {
  const tuck = (seconds, shape) => held(shape, { skill: "tuck planche", seconds });
  const three = [tuck(15), tuck(16), tuck(20)];
  const ready = /If this has felt easy for a few weeks and nothing hurts/;
  assert.doesNotMatch(advise(three[0], three), ready);
  assert.match(advise(three[0], [...three, tuck(15)]), ready);
  for (const other of [tuck(9), tuck(15, { bend: 40 }), { ...tuck(15), skill: "planche" }]) {
    assert.doesNotMatch(advise(three[0], [...three, other]), ready);
  }
});

test("the most dangerous skills are never judged or praised", () => {
  for (const skill of ["iron cross", "maltese", "one-arm handstand", "one-arm front lever", "tuck one-arm front lever"]) {
    const hold = held({}, { skill, advice: "Move." });
    assert.match(advise(hold, Array(9).fill(hold)), /with a coach/);
  }
});

test("holds saved before shapes were measured, and things that are not skills", () => {
  assert.equal(advise({ ...held(), form: undefined, advice: "Move." }, []), "Tip for next time: Move.");
  assert.equal(advise({ ...held(), form: undefined }, []), "");
  assert.equal(advise(held({}, { skill: "not a skill", advice: "Move." }), []), "");
});

test("every version has something to say, without left or right", () => {
  for (const { name, stages } of SKILLS) {
    for (const stage of stages) {
      const hold = held({}, { skill: title(stage, name), seconds: 60 });
      assert.ok(advise(hold, Array(5).fill(hold)).length > 20, hold.skill);
    }
  }
  assert.doesNotMatch(JSON.stringify(TIPS), /\b(left|right)\b/);
});

test("asking whether the legs are apart does not hide a fault", () => {
  const advice = ADVICE["legs-in-line"];
  assert.equal(advise(held({ hips: 28 }, { advice }), []), `Tip for next time: ${TIPS.planche.low}`);
  assert.equal(advise(held({}, { advice }), []), `Tip for next time: ${advice}`);
  assert.equal(advise(held({ hips: 28 }, { advice, clear: false }), []), `Tip for next time: ${advice}`);
});

test("legs together are only questioned from side-on, and not from where that tip sends people", () => {
  const joints = body();
  assert.equal(viewProblem(joints, "pl"), "legs-in-line");
  assert.equal(viewProblem(joints, "hs"), "legs-in-line-handstand");
  joints[6][1] += 60; // the camera has moved round, so the shoulders look wider
  assert.equal(viewProblem(joints, "pl"), null);
  assert.equal(viewProblem(joints, "hs"), null);
});

test("leaning further is not suggested unless the arms were seen to be straight", () => {
  const joints = body({ hips: 35 });
  joints[7][2] = joints[8][2] = 0.2;
  assert.equal(judge({ ...held(), form: summary([measure(joints)]) }), "unseen");
});
