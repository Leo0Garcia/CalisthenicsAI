# CalisthenicsAI

Classifies calisthenics skills from 2D pose keypoints, one video frame at a time.

Status: work in progress. Results below are filled in as they are measured.

## Setup

```bash
uv sync
uv run python -m calisthenicsai.data.download
uv run pytest
uv run python -m calisthenicsai.ml.baseline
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
2. **Baseline.** 26 hand-made features per frame: eight joint angles (elbows,
   shoulders, hips, knees) and the direction of the torso and eight limb segments.
   They ignore where the athlete is in the frame, how large they appear and which
   way they face. Missing joints are filled with the training median, with a flag.
   A logistic regression is trained on these features.
3. **Neural network.** TODO

## Results

Validation set (14,915 frames from 122 videos). The test set has not been used yet.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always predict the most common class | 0.231 | 0.038 |
| Logistic regression on joint angles | 0.752 | 0.768 |

![Baseline confusion matrix](figures/baseline_val_confusion.png)

The baseline is strongest on iron cross (F1 0.966) and planche (0.901). It is
weakest on one-arm handstand (0.494), where 41% of frames are predicted as "none",
and it calls 16% of back lever frames front lever.

## Limitations

TODO

## Layout

```
config.yaml          settings that affect results (seed, dataset, paths)
src/calisthenicsai/data      download, schema and loading
src/calisthenicsai/viz       plotting
src/calisthenicsai/ml        features, split, baseline, model, training, evaluation
tests                data pipeline tests
docs                 plan, glossary, function list, experiment log
```

## References

A. Finocchiaro, G. M. Farinella, A. Furnari. Calisthenics Skills Temporal Video
Segmentation. VISAPP 2024, pages 182-190.
