// The 3D body for the live page, bent to match the drawing. Loaded once the camera is running.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Depth } from "./depth.js";

const STANDING = ["pl", "mal", "hs", "oahs", "lsit", "vsit"]; // skills with flat hands on the floor
const FINGERS = ["index", "middle", "ring", "little"];
const EDGE = 0.11; // metres kept free around the joints
const CROWN = 0.2; // metres from the joint of the head to the top of it
const VIEW = 0.3; // seconds for the view to follow
const GRIP = 0.95; // how far each part of a finger bends round a bar, in radians
const POINT = 0.85; // how far the feet point
const RISE = 0.5; // how far a collarbone lifts with the arm overhead

const vector = (from = [0, 0, 0]) => new THREE.Vector3(...from);
const about = (axis, angle) => new THREE.Quaternion().setFromAxisAngle(vector(axis), angle);
const none = new THREE.Quaternion();

// The turn that takes the axes at rest to these: x is his left, y is up and z is forwards.
const facing = (x, y, z) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));

// The turn that takes `rest` to `to`, both seen from the part they hang from: first forwards or
// back, then sideways, as joints do. `share` is how much of it to make.
function swing(rest, to, share = 1) {
  const reach = Math.hypot(to.y, to.z);
  let bend = Math.atan2(to.z, -to.y) - Math.atan2(rest.z, -rest.y);
  if (bend < -2.1) bend += 2 * Math.PI; // an arm goes further forwards and up than it does back
  bend *= Math.min(1, reach / 0.5); // straight out to the side there is no forwards or back
  const first = about([1, 0, 0], -bend);
  const then = new THREE.Quaternion().setFromUnitVectors(rest.clone().applyQuaternion(first), to);
  if (share === 1) return then.multiply(first);
  return none.clone().slerp(then, share).multiply(about([1, 0, 0], -bend * share));
}

// The skin turns to the colour of the filled line from the hands down, as the drawing does.
// `_reach` is how far along the body each place is, from 0 at the fingers to 1 at the toes, and
// `_shorts` how many metres inside the shorts it is.
function skin(filling) {
  const material = new THREE.MeshStandardMaterial({ color: "#dfe3e6", roughness: 0.5 });
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, filling);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute float _reach, _shorts;\nvarying float vReach, vShorts;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvReach = _reach;\nvShorts = _shorts;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform float fill;\nuniform vec3 filled;\nvarying float vReach, vShorts;")
      .replace("#include <color_fragment>", `#include <color_fragment>
        diffuseColor.rgb = mix(filled, diffuseColor.rgb, smoothstep(fill - 0.002, fill + 0.002, vReach));
        float cloth = smoothstep(-0.001, 0.001, vShorts);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.018, 0.021, 0.025), cloth);`)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.85, cloth);");
  };
  return material;
}

export const loadModel = () => new GLTFLoader().loadAsync(new URL("models/athlete.glb", import.meta.url).href);

export class Body3D {
  // model: from loadModel.
  constructor(canvas, { scene: model }) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.camera = new THREE.OrthographicCamera();
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight("#eef3ff", "#4a5660", 1.5));
    for (const [color, strength, place] of [["#fff8f0", 2.6, [2, 4, 3]], ["#cfe0ff", 1.1, [-4, 0.5, -1]]]) {
      const light = new THREE.DirectionalLight(color, strength);
      light.position.set(...place);
      this.scene.add(light);
    }
    this.filling = { fill: { value: 0 }, filled: { value: new THREE.Color(getComputedStyle(canvas).getPropertyValue("--figure")) } };

    model.updateMatrixWorld(true);
    this.model = model;
    this.bones = {};
    this.rest = {}; // how each bone is turned at rest
    const at = {};
    model.traverse((part) => {
      if (part.isBone) {
        this.bones[part.name] = part;
        this.rest[part.name] = part.getWorldQuaternion(new THREE.Quaternion());
        at[part.name] = part.getWorldPosition(vector());
      } else if (part.isMesh) {
        part.frustumCulled = false; // it is judged by the pose at rest
        part.material = skin(this.filling);
      }
    });
    const long = (a, b) => at[a].distanceTo(at[b]);
    this.depth = new Depth({
      torso: at.armL.clone().add(at.armR).sub(at.thighL).sub(at.thighR).length() / 2,
      arm: long("armL", "fore1L"), fore: long("fore1L", "handL"),
      thigh: long("thighL", "shinL"), shin: long("shinL", "footL"),
      wide: (long("armL", "armR") + long("thighL", "thighR")) / 2,
    });
    const way = (a, b) => at[b].clone().sub(at[a]).normalize();
    this.ways = Object.fromEntries(["L", "R"].map((s) => [s, {
      arm: way(`arm${s}`, `fore1${s}`), fore: way(`fore1${s}`, `hand${s}`), hand: way(`hand${s}`, `middle1${s}`),
      thigh: way(`thigh${s}`, `shin${s}`), shin: way(`shin${s}`, `foot${s}`),
    }]));
    this.scene.add(model);
    this.clear();
  }

  // Forgets the athlete, so the next one is not drawn as a continuation.
  clear() {
    this.depth.clear();
    this.box = null;
    this.flat = null; // how flat the hands are: 0 round a bar, 1 on the floor
    this.last = null;
  }

  // body: from Follower. fill: how much of the body is filled, from 0 to 1. joints and family:
  // see Depth. time: in seconds.
  show(body, fill, joints, family, time) {
    const passed = this.last === null ? Infinity : Math.max(0, time - this.last);
    this.last = time;
    const ease = (seconds) => 1 - Math.exp(-passed / seconds);
    const flat = STANDING.includes(family) ? 1 : 0;
    this.flat = this.flat === null ? flat : this.flat + ease(0.2) * (flat - this.flat);
    const pose = this.depth.step(body, joints, family, passed);
    this.bend(pose, family);
    this.place(pose, ease(VIEW));
    this.filling.fill.value = fill > 0 ? Math.min(fill, 1.01) : -1;
    this.renderer.render(this.scene, this.camera);
  }

  bend({ side, up, front, arms, legs }, family) {
    const [left, high, ahead] = [side, up, front].map(vector);
    const trunk = facing(left, high, ahead);
    const inside = (turn, way) => vector(way).applyQuaternion(turn.clone().invert());
    const turns = {}; // how far each bone is from rest, as the world sees it
    for (const name of ["pelvis", "spine", "chest", "neck", "head"]) turns[name] = trunk;
    ["L", "R"].forEach((s, i) => {
      const out = i ? -1 : 1;
      const ways = this.ways[s];
      const [upper, fore] = arms[i];
      const to = inside(trunk, upper);
      const arm = trunk.clone().multiply(swing(ways.arm, to));
      const forearm = arm.clone().multiply(swing(ways.fore, inside(arm, fore)));
      turns[`clavicle${s}`] = trunk.clone().multiply(about([0, 0, 1], out * RISE * THREE.MathUtils.smoothstep(to.y, -0.2, 1)));
      turns[`cap${s}`] = trunk.clone().multiply(swing(ways.arm, to, 0.5));
      turns[`arm${s}`] = arm;
      turns[`fore1${s}`] = turns[`fore2${s}`] = forearm;
      const hand = forearm.clone().slerp(this.onFloor(ways, out, vector(fore), high, ahead, family), this.flat);
      turns[`hand${s}`] = turns[`thumb1${s}`] = turns[`thumb2${s}`] = hand;
      for (const finger of FINGERS) {
        for (const part of [1, 2, 3]) {
          turns[finger + part + s] = hand.clone().multiply(about([0, 0, 1], -out * part * GRIP * (1 - this.flat)));
        }
      }
      const thigh = trunk.clone().multiply(swing(ways.thigh, inside(trunk, legs[i][0])));
      const shin = thigh.clone().multiply(swing(ways.shin, inside(thigh, legs[i][1])));
      turns[`thigh${s}`] = thigh;
      turns[`shin${s}`] = shin;
      turns[`foot${s}`] = turns[`toe${s}`] = shin.clone().multiply(about([1, 0, 0], POINT));
    });

    // Bones hang from each other, so each is turned relative to the one before it.
    const set = (bone, parent) => {
      const world = turns[bone.name].clone().multiply(this.rest[bone.name]);
      bone.quaternion.copy(parent.clone().invert().multiply(world));
      for (const child of bone.children) if (child.isBone) set(child, world);
    };
    set(this.bones.pelvis, this.bones.pelvis.parent.getWorldQuaternion(new THREE.Quaternion()));
  }

  // The hand with its palm at the end of the arm, and the fingers where they go in that skill.
  onFloor(ways, out, fore, up, front, family) {
    const fingers = ["lsit", "vsit"].includes(family) ? front : ["hs", "oahs"].includes(family) ? front.clone().negate() : up;
    const axes = (along, palm) => {
      const x = along.clone().addScaledVector(palm, -along.dot(palm)).normalize();
      return facing(x, palm, vector().crossVectors(x, palm));
    };
    const palm = vector([-out, 0, 0]);
    palm.addScaledVector(ways.hand, -palm.dot(ways.hand)).normalize();
    return axes(fingers, fore).multiply(axes(ways.hand, palm).invert());
  }

  // Puts the body where the drawing is, and the view around it.
  place({ scale, centre }, share) {
    const { model, bones, camera, canvas } = this;
    const spot = (name) => bones[name].getWorldPosition(vector());
    model.scale.setScalar(scale);
    model.position.set(0, 0, 0);
    model.updateMatrixWorld(true);
    const middle = ["armL", "armR", "thighL", "thighR"].reduce((sum, name) => sum.add(spot(name)), vector()).divideScalar(4);
    model.position.set(centre[0] - middle.x, centre[1] - middle.y, -middle.z);
    model.updateMatrixWorld(true);

    const points = [...Object.keys(bones).map(spot), bones.head.localToWorld(vector([0, CROWN, 0]))];
    const around = new THREE.Box3().setFromPoints(points).expandByScalar(EDGE * scale);
    const now = [around.min.x, around.max.x, around.min.y, around.max.y];
    this.box = this.box ? this.box.map((v, i) => v + share * (now[i] - v)) : now;
    const { clientWidth: width, clientHeight: height } = canvas;
    const sharp = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.floor(width * sharp) || canvas.height !== Math.floor(height * sharp)) {
      this.renderer.setPixelRatio(sharp);
      this.renderer.setSize(width, height, false);
    }
    const [left, right, bottom, top] = this.box;
    const unit = Math.max((right - left) / (width || 1), (top - bottom) / (height || 1)) / 2;
    const [x, y] = [(left + right) / 2, (bottom + top) / 2];
    Object.assign(camera, {
      left: x - unit * width, right: x + unit * width, bottom: y - unit * height, top: y + unit * height,
      near: -4 * scale, far: 4 * scale,
    });
    camera.updateProjectionMatrix();
  }
}
