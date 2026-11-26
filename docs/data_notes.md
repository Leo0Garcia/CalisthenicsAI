# Data notes

Measured on `keypoints_dataset.csv` (SHA-256 in `config.yaml`).

- 101,136 frames from 816 videos. Frames per video: min 2, median 105, max 576.
- 75 keypoint columns: 25 joints, each with x, y and confidence. x and y are
  normalised to 0-1. The first 17 joints are in COCO order.
- Labels are per frame. 585 of the 816 videos contain both skill frames and
  `none` frames, so a video cannot be given a single label.
- Class balance by frames: none 22.9%, V-sit 12.9%, back lever 10.1%, iron cross
  9.7%, planche 8.6%, one-arm handstand 7.9%, front lever 7.5%, maltese 7.2%,
  human flag 6.9%, one-arm front lever 6.3%.
- Missing joints are stored as x = y = confidence = 0. 16.5% of all joint values
  are missing. Shoulders and hips are missing 2-3% of the time; ears, toes and
  heels 26-44%.
- 470 confidence values are slightly above 1 (max 1.053). No x or y is.
- There is no athlete identifier. The only grouping available is `video_name`.
  The same athlete may appear in several videos.
