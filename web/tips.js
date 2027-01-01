// What form.js can say, by skill. docs/form_tips.md lists where each one comes from.
//
// elbows, low, high, knees, legs, below and above are faults: bent arms, hips lower or higher
// than the shoulders, bent knees, low legs, and feet below or above the line of the body.
// `next` is what to try after `times` steady holds of `seconds` or longer. Those numbers are
// coaching habit and coaches disagree on them, so the app calls them a rough guide. Where
// coaches give no usable number, `seconds` is left out and nothing suggests moving up.
// Skills with only a `note` are never judged: a wrong "well done" there could hurt someone.

const SIDE = "Film the next one from your side, a third of the way round to your feet, with your hands and feet in view.";
const HANDSTAND = "Film the next one from your side, a third of the way round to your front or back, with your hands and feet in view.";
const STRAIGHT_SIDE = "Film the next one straight from your side, with your hands and feet in view.";
const LEVEL = "Aim for one level line. If you can’t hold it, use an easier version.";
const BRACE = "Brace your stomach and squeeze your glutes to bring your body into one line.";
const KNEES = "Squeeze your thighs to straighten your knees. If you can’t, go back to a tucked version.";
const HEAVY = "This one is very hard on your elbows and shoulders. Practise it with a coach, and come down before your arms bend.";

export const TIPS = {
  planche: {
    camera: SIDE,
    elbows: "Shorten your lean or use an easier version until you can keep your arms straight.",
    low: "With straight arms, lean slightly further forward over time until your hips reach shoulder height.",
    high: LEVEL,
    knees: KNEES,
    below: "Squeeze your glutes and open your hips a little, so your legs move closer to your body line.",
    above: BRACE,
    next: {
      tuck: { seconds: 15, times: 4, tip: "try short holds with your knees slightly further from your chest." },
      "advanced tuck": { seconds: 10, times: 4, tip: "try slowly opening your knees wider, keeping your arms straight." },
      "one-leg": { tip: "Rest, then match it with the other leg." },
      "half lay": { tip: "Keep your hips still and your arms straight, and add time slowly." },
      straddle: { seconds: 8, times: 4, tip: "try bringing your feet slightly closer together." },
      full: { tip: "Build up time slowly, and stop each hold before your arms bend or your hips drop." },
    },
  },
  "front lever": {
    camera: SIDE,
    elbows: "End the set when your arms bend, rest, then use a version you can hold with straight arms.",
    low: "Keep your hips level with your shoulders, and stop the set when they start to drop.",
    high: LEVEL,
    knees: KNEES,
    below: BRACE,
    above: "Squeeze your glutes and open your hips until your shoulders, hips and knees make one line.",
    next: {
      tuck: { seconds: 15, times: 4, tip: "try short holds with a flatter back and your knees slightly away from your chest." },
      "advanced tuck": { seconds: 10, times: 4, tip: "keep one knee tucked and slowly stretch the other leg out, only as far as you stay level." },
      "one-leg": { seconds: 10, times: 4, tip: "match it with the other leg, then slowly untuck both." },
      "half lay": { tip: "Open your hips a little at a time with your knees bent, and stop where your body stays level." },
      straddle: { seconds: 8, times: 4, tip: "bring your legs slightly closer, and widen them again if your hips drop." },
      full: { tip: "Build up time slowly, and lower your feet first at the end." },
    },
  },
  "back lever": {
    camera: SIDE,
    elbows: "Keep your arms straight. If they bend, use an easier version next time.",
    low: LEVEL,
    high: LEVEL,
    knees: KNEES,
    below: "Squeeze your glutes to straighten your hips. If you can’t, bend your knees to make it easier.",
    above: BRACE,
    next: Object.fromEntries(
      ["tuck", "advanced tuck", "one-leg", "half lay", "straddle"].map((stage) => [
        stage, { tip: "Stay with this version for a few weeks after it feels easy, because tendons catch up slowly." },
      ]).concat([["full", { tip: "Practise getting in and out slowly. Tuck your legs if you start to lose control." }]]),
    ),
  },
  "human flag": {
    camera: "Film the next one level with your hips, facing your chest or back, with the pole and your feet in view.",
    elbows: "Start with your bottom elbow straight and push the pole away. When it bends, end the set.",
    low: "When your hips drop, come down with control. Next set, use an easier version you can keep level.",
    high: LEVEL,
    knees: KNEES,
    below: BRACE,
    above: BRACE,
    next: {
      tuck: { seconds: 10, times: 4, tip: "try opening your tuck slightly." },
      "advanced tuck": { tip: "Rest, then match it with your other hand on top, starting with an easier version." },
      "one-leg": { seconds: 8, times: 4, tip: "match it with the other leg, then try a wide straddle." },
      straddle: { seconds: 8, times: 4, tip: "bring your legs slightly closer, only while your hips stay level." },
      full: { tip: "Build to five seconds with a smooth start and finish before anything harder." },
    },
  },
  handstand: {
    camera: HANDSTAND,
    elbows: "Next time, straighten your elbows and push the floor away before you lift your feet.",
    knees: "Squeeze your thighs to straighten your knees, and push tall through your shoulders.",
    below: "Make one straight line: squeeze your glutes, pull your ribs in and push tall through your shoulders.",
    above: "Make one straight line: squeeze your glutes, pull your ribs in and push tall through your shoulders.",
    next: {
      tuck: { tip: "Push tall through your shoulders and keep your hips high." },
      straddle: { tip: "Push tall through your shoulders and add a second at a time." },
      full: { tip: "Add a second at a time, and stop when your holds get shorter and shakier." },
    },
  },
  "L-sit": {
    camera: STRAIGHT_SIDE,
    elbows: "Press down until your arms are straight. If they keep bending, end the set and rest.",
    knees: "Tighten your thighs and reach your toes away. If your knees still bend, straighten one leg at a time.",
    legs: "Press down, then lift your heels until your legs are level.",
    next: {
      tuck: { seconds: 30, times: 3, tip: "slowly straighten one leg, then lower it and swap." },
      "one-leg": { seconds: 10, times: 3, tip: "match it with the other leg, then try both legs straight for a few seconds." },
      full: { seconds: 30, times: 3, tip: "try short high tuck holds, low to the floor with clear space behind you." },
    },
  },
  "V-sit": {
    camera: STRAIGHT_SIDE,
    elbows: "Press down until your arms are straight. If they keep bending, end the set and rest.",
    knees: "Tighten your thighs and reach your toes away.",
    next: { full: { tip: "Keep it still and build slowly towards ten seconds, with clear space behind you." } },
  },
  "one-arm front lever": { note: HEAVY },
  "one-arm handstand": { note: "This one puts all your weight on one wrist and shoulder. Practise it with a coach and clear space around you." },
  maltese: { note: HEAVY },
  "iron cross": { note: HEAVY },
};
