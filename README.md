# CalisthenicsAI

Classifies calisthenics skills from 2D pose keypoints, one video frame at a time.

Status: work in progress. Results below are filled in as they are measured.

## Setup

```bash
uv sync
uv run python -m calisthenicsai.data.download
uv run pytest
uv run python -m calisthenicsai.ml.baseline     # logistic regression
uv run python -m calisthenicsai.ml.train        # neural network
uv run python scripts/experiments.py            # every experiment, slow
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

Validation set (14,915 frames from 122 videos). **The test set has not been used yet**,
so these numbers are slightly optimistic: the best epoch and the smoothing window were
chosen on this same data. Network scores are the average of three training runs.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always predict the most common class | 0.231 | 0.038 |
| Logistic regression | 0.767 | 0.780 |
| Logistic regression, smoothed | 0.798 | 0.813 |
| Neural network | 0.844 | 0.852 |
| Neural network, smoothed | 0.863 | 0.872 |

![Network confusion matrix](figures/network_val_confusion.png)

### Why the split matters

Splitting frames at random, instead of by video, puts near-copies of validation frames
in training. The score rises without the model getting any better:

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
  athlete or session can appear in both training and validation. Scores on people the
  model has never seen may be lower.
- Labels are per frame, and the exact frame where a hold starts is a judgement call.
- Each frame is classified on its own, and smoothing uses frames from just after the
  current one, so a live version would lag slightly.
- The dataset has one-arm handstands but no regular handstands.

## Layout

```
config.yaml          settings that affect results (seed, dataset, paths)
src/calisthenicsai/data      download, schema and loading
src/calisthenicsai/viz       plotting
src/calisthenicsai/ml        features, split, baseline, model, training, evaluation
scripts              experiments, error analysis, plots and animations
tests                tests for the data pipeline, features, split and training loop
docs                 plan, glossary, function list, experiment log
```

## References

A. Finocchiaro, G. M. Farinella, A. Furnari. Calisthenics Skills Temporal Video
Segmentation. VISAPP 2024, pages 182-190.
