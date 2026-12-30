"""A 3D stick-figure athlete, posed in every skill and seen from random cameras.

The dataset has no labels for progressions, handstands or L-sits, and most of its clips
are filmed from the side. This file makes training poses for both gaps: it sets the
joint angles that define a skill, varies them, and projects the 3D joints into a camera
placed anywhere around the athlete. The output has the same layout as the dataset.

Directions are written in the body's own frame: `up` from hips to shoulders, `front` the
way the chest faces, `left` the athlete's left.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from calisthenicsai.data.schema import JOINTS, joint_index
from calisthenicsai.ml.features import ASPECT_RATIO

STAGES: list[str] = ["full", "straddle", "one-leg", "half lay", "advanced tuck", "tuck"]
LEVER_STAGES = tuple(STAGES)

# Which progressions exist for each family. Families not listed only have "full".
FAMILY_STAGES: dict[str, tuple[str, ...]] = {
    "fl": LEVER_STAGES,
    "bl": LEVER_STAGES,
    "pl": LEVER_STAGES,
    "oafl": LEVER_STAGES,
    "flag": ("full", "straddle", "one-leg", "advanced tuck", "tuck"),
    "hs": ("full", "straddle", "tuck"),
    "lsit": ("full", "one-leg", "tuck"),
}

Vector = np.ndarray


def _unit(v: Vector) -> Vector:
    return v / np.linalg.norm(v)


# Heights above the floor, in body heights, of joints that are resting on it.
WRIST_HEIGHT = 0.03  # palm flat
SEATED_HIP = 0.055
HEEL_DOWN_ANKLE = 0.04
SOLE_BELOW_ANKLE = 0.035
ON_TOES_ANKLE = 0.085


class Body:
    """Turns joint angles into 3D joint positions, in units of the athlete's height."""

    def __init__(self, rng: np.random.Generator, up: Vector, front: Vector):
        self.rng = rng
        self.up = _unit(up)
        self.front = _unit(front - np.dot(front, self.up) * self.up)
        self.left = np.cross(self.up, self.front)
        size = lambda mean: mean * rng.normal(1, 0.06)
        self.torso, self.shoulder, self.hip = size(0.29), size(0.105), size(0.055)
        self.upper_arm, self.forearm = size(0.17), size(0.15)
        self.thigh, self.shin = size(0.235), size(0.235)
        # Height of the bars the hands hold: often none, sometimes parallettes.
        self.bars = 0.0 if rng.random() < 0.5 else rng.uniform(0.04, 0.2)
        self.at: dict[str, Vector] = {}
        for side, sign in (("L", 1), ("R", -1)):
            self.at[side + "Hip"] = sign * self.hip * self.left
            self.at[side + "Shoulder"] = self.torso * self.up + sign * self.shoulder * self.left
        self._head()

    def _head(self) -> None:
        nod = np.radians(self.rng.normal(0, 20))
        up = np.cos(nod) * self.up + np.sin(nod) * self.front
        front = np.cos(nod) * self.front - np.sin(nod) * self.up
        neck = self.torso * self.up
        self.at["Nose"] = neck + 0.115 * up + 0.065 * front
        for side, sign in (("L", 1), ("R", -1)):
            self.at[side + "Eye"] = neck + 0.135 * up + 0.05 * front + sign * 0.018 * self.left
            self.at[side + "Ear"] = neck + 0.125 * up + sign * 0.042 * self.left

    def limb(self, side: str, forward: float, out: float) -> Vector:
        """Direction of a limb in degrees: forward 0 hangs down the body, 90 points to
        the front, 180 is overhead. `out` swings it sideways, away from the body."""
        f, o = np.radians(forward), np.radians(out)
        sign = 1 if side == "L" else -1
        flat = -np.cos(f) * self.up + np.sin(f) * self.front
        return np.cos(o) * flat + sign * np.sin(o) * self.left

    def press_down(self) -> None:
        """Push the shoulders away from the ears, which is what lifts the hips off the
        floor in an L-sit."""
        drop = self.rng.uniform(0.025, 0.06)
        for side in "LR":
            self.at[side + "Shoulder"] = self.at[side + "Shoulder"] - drop * self.up

    def arm(self, side: str, forward: float, out: float = 0, bend: float = 0) -> None:
        elbow = self.at[side + "Shoulder"] + self.upper_arm * self.limb(side, forward, out)
        self.at[side + "Elbow"] = elbow
        self.at[side + "Wrist"] = elbow + self.forearm * self.limb(side, forward + bend, out)

    def arm_towards(self, side: str, direction: Vector) -> None:
        direction = _unit(direction)
        self.at[side + "Elbow"] = self.at[side + "Shoulder"] + self.upper_arm * direction
        self.at[side + "Wrist"] = self.at[side + "Elbow"] + self.forearm * direction

    def leg(
        self, side: str, hip: float, out: float = 0, knee: float = 0, foot: float | None = None
    ) -> None:
        """hip 0 is in line with the body, 90 lifts the thigh to the front. knee 0 is
        straight, 90 a right angle. foot 0 points the toes in line with the shin, 90 is
        flat, as when standing. By default the toes are mostly pointed."""
        joint = self.at[side + "Hip"] + self.thigh * self.limb(side, hip, out)
        self.at[side + "Knee"] = joint
        self.at[side + "Ankle"] = joint + self.shin * self.limb(side, hip - knee, out)
        if foot is None:
            relaxed = self.rng.random() < 0.25
            foot = self.rng.uniform(45, 100) if relaxed else self.rng.uniform(-5, 45)
        self.foot(side, hip - knee, out, foot)

    def foot(self, side: str, shin: float, out: float, angle: float) -> None:
        along = self.limb(side, shin + angle, out)  # from heel to toes
        sole = self.limb(side, shin + angle - 90, out)  # from ankle to sole
        across = np.cross(along, sole) * (1 if side == "L" else -1)  # towards the big toe
        ankle = self.at[side + "Ankle"] + SOLE_BELOW_ANKLE * sole
        self.at[side + "Heel"] = ankle - 0.03 * along
        self.at[side + "BigToe"] = ankle + 0.105 * along + 0.012 * across
        self.at[side + "SmallToe"] = ankle + 0.085 * along - 0.03 * across

    def legs(self, stage: str) -> None:
        """Legs of a lever, planche or flag at a given progression."""
        rng = self.rng
        one = rng.choice(["L", "R"])
        spread = rng.uniform(22, 55)
        hip, knee = {
            "tuck": (rng.uniform(100, 145), rng.uniform(90, 150)),
            "advanced tuck": (rng.uniform(62, 98), rng.uniform(70, 125)),
            "half lay": (rng.uniform(-5, 25), rng.uniform(75, 120)),
            "one-leg": (rng.uniform(70, 140), rng.uniform(80, 140)),
        }.get(stage, (rng.normal(3, 7), abs(rng.normal(0, 6))))
        for side in "LR":
            wobble = rng.normal(0, 5, 3)
            if stage == "straddle":
                self.leg(side, hip + wobble[0], spread + wobble[1], abs(wobble[2]))
            elif stage == "one-leg" and side != one:
                self.leg(side, wobble[0], abs(wobble[1]) / 2, abs(wobble[2]))
            else:
                self.leg(side, hip + wobble[0], abs(wobble[1]) / 2, max(knee + wobble[2], 0))

    def above_floor(self, *joints: str, side: str = "LR") -> float:
        """Height of the lowest of these joints, taking the hands to be on the floor or
        on low bars. Positive means clear of it."""
        names = [s + joint for joint in joints for s in side]
        floor = min(self.at["LWrist"][1], self.at["RWrist"][1]) - WRIST_HEIGHT - self.bars
        return min(self.at[name][1] for name in names) - floor


FOOT = ("Heel", "BigToe", "SmallToe")
UP = np.array([0.0, 1.0, 0.0])
ALONG = np.array([1.0, 0.0, 0.0])
SIDE = np.array([0.0, 0.0, 1.0])


def _tilt(degrees: float) -> Vector:
    """Horizontal body axis, tilted up or down by some degrees."""
    r = np.radians(degrees)
    return np.cos(r) * ALONG + np.sin(r) * UP


def front_lever(rng, stage: str, one_arm: bool = False) -> Body:
    body = Body(rng, _tilt(rng.normal(3, 9)), UP)
    body.legs(stage)
    swing = rng.uniform(45, 88)
    out = rng.uniform(-5, 12)
    if not one_arm:
        for side in "LR":
            body.arm(side, swing + rng.normal(0, 3), out, rng.normal(0, 4))
        return body
    held, free = rng.permutation(["L", "R"])
    body.arm(held, swing, rng.uniform(-15, 10), rng.normal(0, 4))
    if rng.random() < 0.7:  # free arm along the body or on the leg
        body.arm(free, rng.uniform(-15, 40), rng.uniform(0, 25), rng.uniform(0, 40))
    else:
        body.arm(free, rng.uniform(-10, 100), rng.uniform(50, 90), rng.uniform(0, 30))
    return body


def back_lever(rng, stage: str) -> Body:
    body = Body(rng, _tilt(rng.normal(0, 9)), -UP)
    body.legs(stage)
    swing, out = rng.uniform(45, 90), rng.uniform(-5, 12)
    for side in "LR":
        body.arm(side, -swing + rng.normal(0, 3), out, rng.normal(0, 4))
    return body


def _clear_of_floor(make: Callable[[], Body], joints: tuple[str, ...], margin: float) -> Body:
    """Redraw a pose until the given joints are at least `margin` off the floor."""
    for _ in range(100):
        body = make()
        if body.above_floor(*joints) >= margin:
            return body
    return body


def planche(rng, stage: str) -> Body:
    def make() -> Body:
        body = Body(rng, _tilt(rng.normal(4, 9)), -UP)
        body.legs(stage)
        lean, out = rng.uniform(35, 85), rng.uniform(-3, 18)
        for side in "LR":
            body.arm(side, lean + rng.normal(0, 3), out, rng.normal(0, 4))
        return body

    return _clear_of_floor(make, ("Knee", *FOOT), 0.045)


def feet_down(rng, stage: str) -> Body:
    """In position for a planche or maltese, with the feet still on the floor."""
    wide = rng.random() < 0.3  # maltese arms
    lean = rng.uniform(15, 60) if wide else rng.uniform(35, 92)
    out = rng.uniform(42, 75) if wide else rng.uniform(-3, 20)
    if rng.random() < 0.7:  # legs straight, on the toes
        hip, knee = rng.normal(5, 9), abs(rng.normal(0, 8))
    else:  # crouched, about to push off into a tuck
        hip, knee = rng.uniform(60, 125), rng.uniform(60, 130)
    spread = rng.uniform(0, 35) if rng.random() < 0.3 else abs(rng.normal(0, 4))
    wobble = rng.normal(0, 3, (2, 3))
    flat = rng.random() < 0.25
    ankle = HEEL_DOWN_ANKLE if flat else rng.uniform(ON_TOES_ANKLE - 0.02, ON_TOES_ANKLE + 0.02)
    size_state = rng.bit_generator.state

    def tilted(degrees: float) -> Body:
        # The same athlete each time, so that only the slope of the body changes.
        rng.bit_generator.state = size_state
        body = Body(rng, _tilt(degrees), -UP)
        for i, side in enumerate("LR"):
            body.leg(side, hip + wobble[i, 0], spread, max(knee + wobble[i, 1], 0))
            body.arm(side, lean - degrees * 0.5 + wobble[i, 2], out)
        return body

    # Lower the feet by sloping the body until they rest on the floor.
    slopes = np.linspace(-35, 60, 96)
    gaps = [abs(tilted(s).above_floor("Ankle") - ankle) for s in slopes]
    body = tilted(slopes[int(np.argmin(gaps))])
    # Then turn each foot until its lowest point is on the floor.
    for i, side in enumerate("LR"):
        shin = hip + wobble[i, 0] - max(knee + wobble[i, 1], 0)

        def off_floor(angle: float, side: str = side, shin: float = shin) -> float:
            body.foot(side, shin, spread, angle)
            return abs(body.above_floor(*FOOT, side=side) - 0.005)

        body.foot(side, shin, spread, min(np.linspace(40, 170, 53), key=off_floor))
    return body


def seated(rng, stage: str) -> Body:
    """In position for an L-sit, still sitting on the floor."""
    lean = np.radians(rng.normal(-4, 8))
    body = Body(rng, np.cos(lean) * UP + np.sin(lean) * ALONG, ALONG)
    leg = body.thigh + body.shin
    bent = rng.random() < 0.3
    for side in "LR":
        spread = abs(rng.normal(0, 6))
        if bent:  # knees up, feet flat
            knee = rng.uniform(70, 120)
            lift = np.degrees(np.arctan2(np.sin(np.radians(knee)), 1 + np.cos(np.radians(knee))))
            body.leg(side, 90 + np.degrees(lean) + lift, spread, knee, knee - lift)
        else:
            drop = np.degrees(np.arcsin((SEATED_HIP - HEEL_DOWN_ANKLE) / leg))
            level = 90 + np.degrees(lean) - drop
            foot = rng.uniform(25, 100)
            body.leg(side, level + abs(rng.normal(0, 1)), spread, abs(rng.normal(0, 4)), foot)
        # Hands beside the hips, on the floor. The elbows take up any slack.
        shoulder = body.at[side + "Shoulder"][1]
        reach = shoulder - body.at[side + "Hip"][1] + SEATED_HIP - WRIST_HEIGHT - body.bars
        swing = rng.uniform(-25, 15)
        level_reach = (body.upper_arm + body.forearm) * np.cos(np.radians(swing) + lean)
        bend = np.degrees(np.arccos(np.clip(reach / level_reach, 0.2, 1)))
        body.arm(side, swing - bend, rng.uniform(0, 18), 2 * bend)
    return body


def maltese(rng, stage: str) -> Body:
    body = Body(rng, _tilt(rng.normal(2, 7)), -UP)
    body.legs("straddle" if rng.random() < 0.15 else "full")
    lean, out = rng.uniform(15, 60), rng.uniform(42, 75)
    for side in "LR":
        body.arm(side, lean + rng.normal(0, 4), out + rng.normal(0, 3), rng.normal(0, 4))
    return body


def iron_cross(rng, stage: str) -> Body:
    body = Body(rng, UP + rng.normal(0, 0.06, 3), ALONG)
    hip = 90 if rng.random() < 0.15 else 0
    for side in "LR":
        body.leg(side, hip + rng.normal(0, 6), abs(rng.normal(0, 4)), abs(rng.normal(0, 6)))
        body.arm(side, rng.normal(5, 12), rng.uniform(72, 98), rng.normal(0, 5))
    return body


def human_flag(rng, stage: str) -> Body:
    body = Body(rng, _tilt(rng.normal(0, 12)), SIDE * rng.choice([-1, 1]))
    body.legs(stage)
    top = "L" if body.left[1] > 0 else "R"
    wide = rng.uniform(25, 60)
    for side in "LR":
        angle = np.radians(wide + rng.normal(0, 6)) * (1 if side == top else -1)
        body.arm_towards(side, np.cos(angle) * body.up + np.sin(angle) * UP)
    return body


def handstand(rng, stage: str, one_arm: bool = False) -> Body:
    lean = rng.normal(0, 0.09, 3)
    body = Body(rng, -UP + lean, ALONG)
    if stage == "straddle" or (one_arm and rng.random() < 0.6):
        spread = rng.uniform(25, 80)
        for side in "LR":
            body.leg(side, rng.normal(0, 12), spread + rng.normal(0, 5), abs(rng.normal(0, 6)))
    elif stage == "tuck":
        for side in "LR":
            body.leg(side, rng.uniform(75, 130), abs(rng.normal(0, 5)), rng.uniform(80, 140))
    else:
        for side in "LR":
            body.leg(side, rng.normal(0, 9), abs(rng.normal(0, 4)), abs(rng.normal(0, 7)))
    held, free = rng.permutation(["L", "R"])
    body.arm(held, 180 + rng.normal(0, 9), rng.normal(0, 6), rng.normal(0, 5))
    if one_arm:
        body.arm(free, rng.uniform(-20, 60), rng.uniform(0, 95), rng.uniform(0, 25))
    else:
        body.arm(free, 180 + rng.normal(0, 9), rng.normal(0, 6), rng.normal(0, 5))
    return body


def l_sit(rng, stage: str) -> Body:
    """Hips and feet off the floor, legs level."""

    def make() -> Body:
        return _clear_of_floor(lambda: _l_sit(rng, stage), FOOT, 0.035)

    return _clear_of_floor(make, ("Hip",), SEATED_HIP + 0.02)


def _l_sit(rng, stage: str) -> Body:
    lean = np.radians(rng.normal(-3, 9))
    body = Body(rng, np.cos(lean) * UP + np.sin(lean) * ALONG, ALONG)
    body.press_down()
    hip = 90 + np.degrees(lean) + rng.normal(0, 9)  # thighs level with the ground
    one = rng.choice(["L", "R"])
    for side in "LR":
        bent = stage == "tuck" or (stage == "one-leg" and side == one)
        knee = rng.uniform(65, 130) if bent else abs(rng.normal(0, 6))
        lift = rng.uniform(0, 30) if bent else 0
        body.leg(side, hip + lift + rng.normal(0, 3), abs(rng.normal(0, 5)), knee)
        body.arm(side, rng.normal(0, 9), rng.uniform(0, 14), rng.normal(0, 4))
    return body


def v_sit(rng, stage: str) -> Body:
    back = np.radians(rng.uniform(0, 50))
    body = Body(rng, np.cos(back) * UP - np.sin(back) * ALONG, ALONG)
    body.press_down()
    raised = rng.uniform(28, 85)  # legs above level, in degrees
    spread = rng.uniform(0, 30) if rng.random() < 0.3 else abs(rng.normal(0, 4))
    for side in "LR":
        body.leg(side, 90 + raised - np.degrees(back), spread, abs(rng.normal(0, 6)))
        body.arm(side, rng.uniform(-45, 0) - np.degrees(back) / 2, rng.uniform(0, 14))
    return body


def no_skill(rng, stage: str) -> Body:
    """Everyday and in-between poses that must not be named as a skill."""
    kind = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
    r = rng.uniform
    lean = np.radians(r(-10, 25))
    body = Body(rng, np.cos(lean) * UP + np.sin(lean) * ALONG, ALONG)
    if kind <= 2:  # standing or walking, arms anywhere below the shoulders
        for side in "LR":
            body.leg(side, r(-25, 30), abs(rng.normal(0, 8)), r(0, 30), r(70, 110))
            body.arm(side, r(-30, 80), r(0, 35), r(0, 110))
    elif kind == 3:  # squatting or crouching, hands towards the floor
        for side in "LR":
            body.leg(side, r(90, 140), r(0, 35), r(90, 150), r(70, 120))
            body.arm(side, r(20, 90), r(0, 20), r(0, 60))
    elif kind == 4:  # sitting on the floor or a chair, elbows bent
        knee = r(0, 110)
        for side in "LR":
            body.leg(side, 90 + r(-8, 15), r(0, 25), knee)
            body.arm(side, r(-40, 60), r(5, 40), r(35, 120))
    elif kind == 5:  # hanging from a bar, sometimes with the knees up
        lift = r(0, 110) if rng.random() < 0.5 else 0
        bend = r(0, 110) if lift else r(0, 15)
        for side in "LR":
            body.leg(side, lift + rng.normal(0, 5), abs(rng.normal(0, 5)), bend)
            body.arm(side, 180 + rng.normal(0, 12), r(0, 25), -r(0, 25))
    elif kind == 6:  # support on straight arms, legs down
        for side in "LR":
            body.leg(side, r(-20, 35), abs(rng.normal(0, 5)), r(0, 90))
            body.arm(side, rng.normal(0, 10), r(0, 18), r(0, 20))
    elif kind == 8:  # crow or frog stand: bent arms, knees on elbows
        body = Body(rng, _tilt(r(-30, 15)), -UP)
        for side in "LR":
            body.leg(side, r(100, 135), r(15, 45), r(100, 150))
            body.arm(side, r(20, 60), r(5, 30), r(35, 80))
    elif kind == 9:  # kicking up: hands down, one leg still low
        body = Body(rng, _tilt(-r(25, 80)), -UP)
        low, high = rng.permutation(["L", "R"])
        body.leg(low, r(70, 130), r(0, 15), r(0, 60))
        body.leg(high, r(-40, 40), r(0, 15), r(0, 50))
        for side in "LR":
            body.arm(side, r(120, 180), r(0, 12), r(0, 15))
    elif kind == 10:  # folded inverted hang, on the way into a lever
        body = Body(rng, _tilt(-r(20, 80)), UP)
        for side in "LR":
            body.leg(side, r(90, 150), abs(rng.normal(0, 6)), r(0, 120))
            body.arm(side, r(0, 45), r(0, 12), r(0, 20))
    elif kind == 11:  # lying down
        body = Body(rng, _tilt(r(-5, 5)), UP * rng.choice([-1, 1]))
        for side in "LR":
            body.leg(side, r(-5, 15), r(0, 20), r(0, 30))
            body.arm(side, r(-10, 30), r(5, 80), r(0, 90))
    else:  # kneeling
        for side in "LR":
            body.leg(side, r(0, 60), r(0, 15), r(80, 140))
            body.arm(side, r(-20, 80), r(0, 25), r(0, 90))
    return body


POSES: dict[str, Callable[[np.random.Generator, str], Body]] = {
    "fl": front_lever,
    "oafl": lambda rng, stage: front_lever(rng, stage, one_arm=True),
    "bl": back_lever,
    "pl": planche,
    "mal": maltese,
    "ic": iron_cross,
    "flag": human_flag,
    "hs": handstand,
    "oahs": lambda rng, stage: handstand(rng, stage, one_arm=True),
    "lsit": l_sit,
    "vsit": v_sit,
    "feet": feet_down,
    "seat": seated,
    "none": no_skill,
}


# Limbs that can hide a joint behind them: their two ends and half their thickness, in
# body heights.
LIMBS = [
    ("Hip", "Knee", 0.045),
    ("Knee", "Ankle", 0.03),
    ("Heel", "BigToe", 0.025),
    ("Shoulder", "Elbow", 0.03),
    ("Elbow", "Wrist", 0.025),
]
LEG = ("Hip", "Knee", "Ankle", *FOOT)
# Pose models place hips and shoulders from the torso, so they find them even when hidden.
CAN_HIDE = ("Knee", "Ankle", *FOOT, "Elbow", "Wrist")
# How often the pose model loses the far leg altogether. It happens with every progression,
# also when the legs do not overlap: half of the time the leg is missing, and otherwise it
# is drawn on top of the near one. The network has to learn that one leg settles little.
LOST_LEG = 0.15


def _behind_a_limb(names: list[str], points: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Which joints the camera cannot see because another arm or leg is in front."""
    hidden = np.zeros(len(names), bool)
    for side in "LR":
        for start, end, half_width in LIMBS:
            a, b = names.index(side + start), names.index(side + end)
            line = points[b] - points[a]
            # The nearest point of the limb to each joint, as seen in the picture.
            along = np.clip((points - points[a]) @ line / max(line @ line, 1e-9), 0, 1)
            gap = np.linalg.norm(points - points[a] - along[:, None] * line, axis=1)
            limb_depth = depth[a] + along * (depth[b] - depth[a])
            hidden |= (
                (gap * limb_depth < half_width)
                & (limb_depth < depth - 0.02)
                & [
                    n[1:] in CAN_HIDE and (n[0], n[1:] in LEG) != (side, start in LEG)
                    for n in names
                ]
            )
    return hidden


def film(
    body: Body, rng: np.random.Generator, around: float | None = None, height: float | None = None
) -> np.ndarray:
    """What a camera sees: (25, 3) keypoints in the dataset's layout.

    `around` is the camera's direction in degrees, 90 being side-on for levers, planches
    and sits, and 0 looking along the body. `height` is how far it looks down (positive)
    or up. Both are random unless given. Joints get noise, some go missing, and left and
    right legs are sometimes confused, as happens with a real pose model. In half of the
    shots every joint behind another limb is missing; in the rest the model guesses it.
    In some shots (`LOST_LEG`) the whole far leg is missing or drawn on top of the near one.
    """
    around = np.radians(rng.uniform(0, 360) if around is None else around)
    height = np.radians(rng.uniform(-25, 40) if height is None else height)
    roll = np.radians(rng.normal(0, 4))
    names = list(body.at)
    points = np.array([body.at[name] for name in names])
    points = points - points.mean(axis=0)

    towards = np.array(
        [np.cos(height) * np.cos(around), np.sin(height), np.cos(height) * np.sin(around)]
    )
    right = np.cross(UP, towards)
    right /= np.linalg.norm(right)
    above = np.cross(towards, right)
    distance = rng.uniform(1.6, 5)  # in body heights; close cameras distort more
    depth = distance - points @ towards
    x, y = (points @ right) / depth, (points @ above) / depth
    x, y = x * np.cos(roll) - y * np.sin(roll), x * np.sin(roll) + y * np.cos(roll)
    hidden = _behind_a_limb(names, np.stack([x, y], axis=1), depth) & (rng.random() < 0.5)
    scale = np.sqrt((x**2 + y**2).mean())
    noise = rng.normal(0, rng.uniform(0.01, 0.06), (2, len(names)))
    x, y = x / scale + noise[0], y / scale + noise[1]
    if rng.random() < LOST_LEG:
        legs = [[names.index(side + joint) for joint in ("Knee", "Ankle", *FOOT)] for side in "LR"]
        near, far_leg = sorted(legs, key=lambda leg: depth[leg].sum())
        if rng.random() < 0.5:
            hidden[far_leg] = True
        else:
            x[far_leg] = x[near] + rng.normal(0, 0.05, len(near))
            y[far_leg] = y[near] + rng.normal(0, 0.05, len(near))

    out = np.zeros((len(JOINTS), 3), dtype=np.float32)
    swap = rng.random() < 0.06
    far = depth > np.median(depth)
    rate = rng.choice([0.0, 0.05, 0.2], p=[0.4, 0.4, 0.2])
    head = {"Nose", "LEye", "REye", "LEar", "REar"}
    for i, name in enumerate(names):
        chance = rate * (1.6 if far[i] else 0.6) + (0.15 if name in head or name[1:] in FOOT else 0)
        if rng.random() < chance or hidden[i]:
            continue
        if swap and name[1:] in ("Hip", "Knee", "Ankle", *FOOT):
            name = {"L": "R", "R": "L"}[name[0]] + name[1:]
        # 0.1 keeps the pose small and centred, like a person in a real frame.
        out[joint_index(name)] = (0.5 + 0.1 * x[i] / ASPECT_RATIO, 0.5 - 0.1 * y[i], 1)
    return out


def generate(
    per_stage: int, rng: np.random.Generator, none_share: float = 0.25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keypoints, family and stage for `per_stage` poses of every skill and progression."""
    keypoints, families, stages = [], [], []
    skills = [f for f in POSES if f not in ("none", "feet", "seat")]
    plan = [(f, s, per_stage) for f in skills for s in FAMILY_STAGES.get(f, ("full",))]
    total = sum(n for _, _, n in plan)
    plan.append(("none", "full", int(total * none_share / (1 - none_share))))
    # These two are told apart from a planche and an L-sit by small differences, so the
    # network gets more of them.
    plan += [("feet", "full", 4 * per_stage), ("seat", "full", 3 * per_stage)]
    for family, stage, count in plan:
        for _ in range(count):
            keypoints.append(film(POSES[family](rng, stage), rng))
            families.append(family)
            stages.append(stage)
    return np.array(keypoints), np.array(families), np.array(stages)
