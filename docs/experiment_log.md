# Experiment log

| Date | Change | Result | Notes |
|---|---|---|---|
| 2026-11-26 | Downloaded and checked the dataset | 101,136 frames, 816 videos, 10 classes | See data_notes.md |
| 2026-11-27 | Split by video with GroupShuffleSplit, 70/15/15, seed 42, not stratified | 571 / 122 / 123 videos; 70,179 / 16,460 / 14,497 frames | No video shared between sets. Class balance uneven: front lever is 8.3% of train frames, 8.0% of val, 2.9% of test (79 / 15 / 9 videos). Human flag 5.5% / 11.3% / 8.4%. |
| 2026-12-29 | Split stratified on each video's skill (train_test_split on the video table), 70/15/15, seed 42 | 571 / 122 / 123 videos; 71,488 / 14,915 / 14,733 frames | Every skill has the same number of videos in val and test, give or take one. Front lever now 7.6% / 8.6% / 5.8% of frames. Largest gap for any class fell from 8.4 points (V-sit) to 4.2 (one-arm handstand). Frame shares still differ because videos differ in length. |
| 2026-12-29 | Floor: always predict the most common class | Validation accuracy 0.231, macro-F1 0.038 | "none" is 23% of frames. |
| 2026-12-29 | Baseline: logistic regression on 26 joint-angle and segment-direction features, median imputation with missing flags, standardised | Validation accuracy 0.752, macro-F1 0.768 | Best: iron cross F1 0.966, planche 0.901. Worst: one-arm handstand 0.494, none 0.567. 41% of one-arm handstand frames predicted as none; 16% of back lever frames predicted as front lever. Test set not used. |
| 2026-12-29 | Same baseline with frames split at random instead of by video | Validation accuracy 0.776, macro-F1 0.794 | Random split overstates macro-F1 by 0.027. The gap is small because logistic regression is too simple to memorise individual videos; repeat with the neural network. |
