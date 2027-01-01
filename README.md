# CalisthenicsAI

Recognises calisthenics skills from video. A pose model finds the athlete's joints, and
a small neural network names the skill they are holding: back lever, front lever, human
flag, iron cross, maltese, one-arm front lever, one-arm handstand, planche or V-sit.

On 123 videos kept back for the final test, it scores 0.884 macro-F1 (0.871 accuracy).

## Camera app

```bash
python3 -m http.server 8000 -d web
```

Open http://localhost:8000. Use the camera or open a video. The page names the skill and
version, times the hold, and opens a list of your holds when you stop or the video ends.
Holds and best times are saved in your browser, and you can correct a wrong name. Nothing
is uploaded. An internet connection is needed to load ONNX Runtime.

The app also names skills the dataset has no labels for:

| Skill | Versions |
|---|---|
| Front lever, one-arm front lever, back lever, planche | tuck, advanced tuck, half lay, one-leg, straddle, full |
| Human flag | tuck, advanced tuck, one-leg, straddle, full |
| Handstand | tuck, straddle, full |
| L-sit | tuck, one-leg, full |
| Maltese, iron cross, V-sit, one-arm handstand | full |

It learned them from two sources. Some were already in the dataset's unlabelled frames,
because athletes pass through tucks and two-arm handstands on the way into a skill. The
rest come from a simulated 3D athlete, posed in every version and seen by a camera placed
anywhere around it (`ml/athlete.py`). That also teaches the network camera angles the
dataset has few examples of.

From some sides, one leg hides the other, and the pose model leaves the hidden one out. The
simulated athlete loses joints the same way, so the network learns that one leg settles
little. Full and straddle can still look the same from there, so until one version is
clearly the likeliest the app says that the version is unclear.

The app also says when the camera is in a bad place and where to move it (`web/view.js`).
Side-on is close to the worst direction for telling a straddle from a full hold: a simulated
straddle planche is named correctly 49% of the time from there, and 93% from halfway between
the side and the feet. Sometimes the pose model draws both legs along the near one. That
looks exactly like a full hold from the side, so the app can only ask "Legs apart?". It
suggests a third of the way round instead of halfway, because body angles are read better
there: straddle levers and planches are then named correctly 68 to 86% of the time.

After a hold the app gives one tip on form (`web/form.js`). Fixed rules compare the elbows,
knees and body line with set limits and pick a sentence written in advance (`web/tips.js`).
It only mentions large faults that last for most of the hold, and it says when it could not
tell. [docs/form_tips.md](docs/form_tips.md) has the rules, their limits and the sources.

A position only counts as a skill once it is off the floor. The network can answer "feet
on the floor" and "sitting", learned from real frames of athletes about to lift off and
from the simulated athlete. The app also finds the floor itself (`web/floor.js`): the
camera stays still, so it remembers how low the ankles have been at each spot and measures
the feet and hips up from there. That is what separates an L-sit from sitting, which look
almost the same in a single picture.

Two pose models work together (`web/pose.js`). YOLO26-pose finds the athlete once, then
RTMPose reads 23 joints from a close-up, including heels and toes, and follows the athlete
from frame to frame. The close-up is turned so that the body is upright, because pose
models are poor at reading people who are upside down. In a test clip of a person turning
through a full circle, it never lost them and read the body angle to within 1 degree.

The app draws the athlete as lines or as a 3D body (`web/body3d.js`). The 3D body downloads
after the camera has started, and the lines stay up until it is ready. A camera only gives a
flat picture, so how far each limb points towards it is worked out from how short the limb
looks (`web/depth.js`).

| Check | Skill | Version |
|---|---|---|
| 106 real frames labelled by eye, from test videos | 88 right (83%) | 46 of 54 right |
| Simulated athlete, side-on | 90% | 84% |
| Simulated athlete, 60 degrees to the body | 90% | 86% |
| Simulated athlete, 30 degrees to the body | 90% | 87% |
| Simulated athlete, looking along the body | 87% | 78% |

| Real frames called planche or maltese, test videos | Before | After |
|---|---|---|
| In position, feet still down (73 frames, 9 videos; lower is better) | 21% | 11% |
| Held off the floor (2,139 frames, 31 videos; higher is better) | 94% | 94% |

The simulated athlete now also loses a whole leg in some pictures, which makes those rows
harder than before. The second table is the network alone. The floor measurement has only been checked on
simulated clips. For planches and levers it is used only when the camera is near side-on.

These are checks, not a test score. Unclear frames were left out of the hand labels, and
the way L-sits are picked out was improved after a first look at them. Real tuck, one-leg
and straddle examples are few, so those versions still need testing on filmed clips.

## Setup

```bash
uv sync
uv run python -m calisthenicsai.data.download
uv run pytest
uv run python -m calisthenicsai.ml.baseline     # logistic regression
uv run python -m calisthenicsai.ml.train        # neural network
uv run python scripts/experiments.py            # every experiment, slow
uv run python scripts/final_test.py             # test-set scores
uv run python -m calisthenicsai.ml.app_model    # network for the camera app
uv run python scripts/check_app_model.py       # checks on it
uv run python scripts/check_feet.py            # feet down against held
node --test web/tests/*.test.mjs                # browser code
```

## Data

Training data is the keypoints dataset from Finocchiaro, Farinella and Furnari,
"Calisthenics Skills Temporal Video Segmentation" (VISAPP 2024). It is not
redistributed here; the download step fetches it from the authors' repository and
checks its SHA-256.

- 101,136 frames from 816 videos
- 25 keypoints per frame, each with x, y (normalised to 0-1) and a confidence score
- 10 classes: back lever, front lever, human flag, iron cross, maltese, one-arm
  front lever, one-arm handstand, planche, V-sit, and none

The dataset has no athlete identifier, so the train/validation/test split is
grouped by video. See Limitations.

## Method

1. **Split.** Videos are split 70/15/15 into train, validation and test, stratified
   on the skill each video shows. Every frame of a video stays in one set, because
   neighbouring frames are near-duplicates.
2. **Joints.** Only the 17 COCO joints are used, out of the dataset's 25. The other
   eight are not produced by most pose models, and dropping them did not lower the
   network's validation score.
3. **Baseline.** 28 hand-made features per frame: eight joint angles (elbows,
   shoulders, hips, knees) and the direction of the torso, eight limb segments and the
   face. The face direction separates chest up (front lever) from chest down (back
   lever). Missing values are filled with the training median, with a flag. A logistic
   regression is trained on these features.
4. **Neural network.** The joint positions are centred on the body and scaled to a
   common size, giving 51 inputs (x, y and confidence for 17 joints). A multilayer
   perceptron with hidden layers of 256 and 128 units is trained in PyTorch with
   cross-entropy loss, AdamW, dropout and random left-right mirroring. Training stops
   when validation macro-F1 stops improving, and the best epoch is kept.
5. **Smoothing.** Class probabilities are averaged over 15 neighbouring frames of the
   same video (about 0.6 seconds) before the class is chosen.

## Results

Test set: 14,733 frames from 123 videos, opened once, after every setting was fixed.
Network scores are the average of three training runs.

| Model | Accuracy | Macro-F1 | Macro-F1 on validation |
|---|---|---|---|
| Always predict the most common class | 0.227 | 0.037 | 0.038 |
| Logistic regression | 0.772 | 0.791 | 0.780 |
| Logistic regression, smoothed | 0.796 | 0.817 | 0.813 |
| Neural network | 0.854 | 0.867 | 0.852 |
| Neural network, smoothed | 0.871 | **0.884** | 0.872 |

Redrawing the test videos at random 2,000 times gives a 95% range of 0.847 to 0.911 for
the smoothed network, and 0.041 to 0.100 for its lead over the smoothed baseline.

![Test confusion matrix](figures/test_confusion.png)

The weakest classes are "none" (F1 0.743) and one-arm front lever (0.827), in the run
shown above.

### Why the split matters

Splitting frames at random, instead of by video, puts near-copies of validation frames
in training. On validation data, the score rises without the model getting any better:

| Model | Split by video | Random frames | Overstated by |
|---|---|---|---|
| Logistic regression, macro-F1 | 0.780 | 0.818 | 0.038 |
| Neural network, macro-F1 | 0.852 | 0.938 | 0.086 |

### Where the network goes wrong

From one training run, before smoothing (`scripts/error_analysis.py`):

- 16 of the 122 validation videos hold half of all errors.
- "None" frames are called a skill 61% of the time within 5 frames of a hold starting
  or ending, and 12% of the time when at least 80 frames away.
- The error rate is 7% when no joints are missing and 30% when 11 or more are.
- Taking the most common skill prediction over a whole video names the right skill for
  112 of 120 videos.

## Limitations

- The dataset has no athlete identifier, so sets are separated by video, not by person.
  Neighbouring video numbers look more alike than distant ones, which suggests the same
  athlete or session can appear in more than one set. Scores on people the model has
  never seen may be lower.
- Labels are per frame, and the exact frame where a hold starts is a judgement call.
- Each frame is classified on its own, and smoothing uses frames from just after the
  current one, so a live version would lag slightly.
- The camera app uses different pose models from the one that made the
  dataset. The network relied heavily on the original confidence scores: setting them
  all to 1 lowered validation macro-F1 from 0.875 to 0.613. The app therefore uses a
  separate network that sees only whether each joint was found. Its accuracy on camera
  footage has not been measured, and the test score above is not a score for the app.

## Layout

```
config.yaml          settings that affect results (seed, dataset, paths)
src/calisthenicsai/data      download, schema and loading
src/calisthenicsai/viz       plotting
src/calisthenicsai/ml        features, split, baseline, model, training, evaluation
scripts              experiments, error analysis, plots and animations
web                  camera app (runs in the browser)
tests                tests for the data pipeline, features, split and training loop
docs                 plan, glossary, function list, experiment log
```

## References

A. Finocchiaro, G. M. Farinella, A. Furnari. Calisthenics Skills Temporal Video
Segmentation. VISAPP 2024, pages 182-190.

## Licence

AGPL-3.0, because the camera app includes YOLO26-pose from Ultralytics, which uses that
licence. RTMPose is from OpenMMLab's MMPose, under Apache 2.0. The keypoints dataset belongs to its authors and is not included.

The 3D body (`web/models/athlete.glb`) is reshaped from "Body Male - Realistic" by Dan Ulrich,
in Blender Studio's Human Base Meshes, which is CC0 (public domain).
