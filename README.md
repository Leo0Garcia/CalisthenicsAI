# CalisthenicsAI

Classifies calisthenics skills from 2D pose keypoints, one video frame at a time.

Status: work in progress. Results below are filled in as they are measured.

## Setup

```bash
uv sync
uv run python -m calisthenicsai.data.download
uv run pytest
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

TODO

## Results

TODO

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
