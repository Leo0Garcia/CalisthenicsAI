# Glossary

| Term | Definition | Where it appears in the code |
|---|---|---|
| Keypoint | One body joint found by a pose model, stored as x, y and a confidence score. | `data/schema.py`, `data/load.py` |
| Feature | A number describing an example that the model is given as input, such as the angle at the left elbow. | `ml/features.py` |
| Label | The correct answer for an example. Here, the skill shown in a frame. | `skill_id` column |
| Train / validation / test split | Three separate parts of the data. The model learns from train, decisions are made on validation, and test is used once for the final number. | `ml/split.py` |
| Data leakage | Information from validation or test reaching training, which makes scores look better than they are. | Prevented in `ml/split.py`; measured in `scripts/random_vs_video_split.py` |
| Grouped split | A split where related rows stay together. Here, every frame of a video goes to the same set. | `split_by_video` |
| Stratification | Making each set hold the same share of every class. | `stratify=` in `split_by_video` |
| Random seed | A fixed number that makes random steps repeatable, so two runs give the same split. | `config.yaml`, `random_state=` |
| Baseline | A simple model that sets the score a more complex model has to beat. | `ml/baseline.py` |
| Logistic regression | A classifier that computes one weighted sum of the features per class and picks the class with the highest. | `build_baseline` |
| Logits | The raw weighted sums a classifier produces, one per class, before they are turned into probabilities. | Inside `LogisticRegression` |
| Softmax | The function that turns logits into probabilities that add up to 1. | Inside `LogisticRegression` |
| Imputation | Filling in missing values, here with the feature's median from the training set. | `SimpleImputer` in `build_baseline` |
| Standardisation | Rescaling each feature to mean 0 and standard deviation 1, using statistics from the training set. | `StandardScaler` in `build_baseline` |
| Pipeline | A chain of steps fitted together, so preprocessing learns only from training data. | `build_baseline` |
| Accuracy | The share of examples predicted correctly. | `ml/evaluate.py` |
| Precision | Of the frames predicted as a class, the share that really are that class. | `ml/evaluate.py` |
| Recall | Of the frames that really are a class, the share the model found. | `ml/evaluate.py` |
| F1 | A single score combining precision and recall (their harmonic mean); low if either is low. | `ml/evaluate.py` |
| Macro-F1 | The plain average of every class's F1, so small classes count as much as large ones. | `ml/evaluate.py` |
| Confusion matrix | A table of true class against predicted class, showing which classes get mixed up. | `ml/evaluate.py`, `viz/plots.py` |
