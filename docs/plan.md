# Plan

| # | Milestone | Output |
|---|---|---|
| 0 | Setup | Repo, environment, dataset download, data tests |
| 1 | Understand the data | Example plots, notes on missing joints and class balance |
| 2 | Baseline | Split by video, joint-angle features, logistic regression, accuracy and macro-F1 |
| 3 | Features and data loading | Normalised keypoint tensors, Dataset, DataLoader |
| 4 | Neural network | Model, loss, optimiser, training and validation loops, experiments |
| 5 | Evaluation | Test-set metrics against the baseline, confusion matrix, error analysis |
| 6 | Own footage | Pose extraction on locally filmed clips, tested as unseen people and cameras |
| 7 | Movements (stretch) | Sequence model over windows of frames |
| 8 | Form scoring (stretch) | Quality score within one skill |
| 9 | Write-up | README results and limitations |

Rules that hold throughout:

- The test set is used once, at the end. All tuning happens on validation data.
- Frames from one video never appear in more than one split.
- Seeds are fixed in `config.yaml`.
- Every run goes in `experiment_log.md`, including the bad ones.
