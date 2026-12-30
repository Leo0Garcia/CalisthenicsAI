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
| Neural network | Layers of weighted sums with a non-linear step between them, which lets it learn its own features. | `ml/model.py` |
| Multilayer perceptron (MLP) | The simplest neural network: every unit in a layer connects to every unit in the next. | `SkillNet` |
| ReLU | The non-linear step: negative values become 0. Without it, stacked layers would collapse into one linear layer. | `SkillNet` |
| Tensor | PyTorch's array type, which can also track gradients. | `ml/dataset.py` |
| Batch | A small group of examples (256 here) processed together before the weights are updated. | `make_loader` |
| Epoch | One full pass over the training set. | `fit` |
| Loss | A number for how wrong the predictions are. Training tries to lower it. | `train_one_epoch` |
| Cross-entropy | The loss used for classification: large when the model gives the correct class a low probability. | `nn.CrossEntropyLoss` in `fit` |
| Gradient | For each weight, how much the loss would change if that weight went up slightly. | `loss.backward()` |
| Backpropagation | The method that computes every gradient by working backwards from the loss. | `loss.backward()` |
| Optimiser | The rule that turns gradients into weight updates. | `torch.optim.AdamW` in `fit` |
| Learning rate | How big each weight update is. Too high and training is unstable; too low and it is slow. | `config.yaml` |
| Normalisation | Centring and rescaling each pose so position and size in the frame do not matter. | `normalise_keypoints` |
| Data augmentation | Making extra training examples by changing existing ones in ways that keep the label, such as mirroring. | `mirror`, `PoseDataset` |
| Overfitting | Learning details of the training set that do not carry over: training loss falls while validation loss rises. | `too_long` in `scripts/experiments.py` |
| Regularisation | Anything that discourages overfitting, such as dropout or weight decay. | `config.yaml` |
| Dropout | Randomly switching off units during training so the network cannot rely on any single one. | `SkillNet` |
| Weight decay | Pulling weights slightly towards zero at each step. | `AdamW` in `fit` |
| Early stopping | Ending training when the validation score stops improving, and keeping the best epoch. | `fit` |
| Hyperparameter | A setting chosen by a person rather than learned, such as the learning rate. | `config.yaml` |
| Temporal smoothing | Averaging predictions over neighbouring frames to remove flicker. | `ml/smooth.py` |
| Synthetic data | Training examples made by a program instead of collected. | `ml/athlete.py` |
| Projection | Turning 3D points into the flat picture a camera would see. | `film` in `ml/athlete.py` |
| Sim-to-real gap | The drop in accuracy when a model trained on simulated data meets real data. | Experiment log, 2026-12-29 |
| Multi-task network | One network with several outputs that share hidden layers, here skill and version. | `AppNet` in `ml/app_model.py` |
