# Functions and classes used

| Name | Library | What it does | Why it is used here |
|---|---|---|---|
| `train_test_split` | scikit-learn | Splits a list of items into two parts, optionally keeping class shares equal with `stratify`. | Splits the list of videos, stratified on each video's skill. Called twice to get three sets. |
| `GroupShuffleSplit` | scikit-learn | Splits rows so that rows sharing a group stay together. | First version of the split, kept for comparison. It cannot stratify. |
| `DataFrame.groupby(...).first()` | pandas | Takes the first value in each group. | Finds each video's skill from its frame labels. |
| `Series.reindex` | pandas | Rebuilds a Series against a new index, filling gaps with a chosen value. | Adds back the nine videos with no skill frames, labelled "none". |
| `Series.isin` | pandas | Marks rows whose value is in a given list. | Selects the frames belonging to each set's videos. |
| `SimpleImputer` | scikit-learn | Replaces missing values with a statistic and can add a "was missing" column. | 16.5% of joints are missing, which leaves gaps in the angle features. |
| `StandardScaler` | scikit-learn | Rescales features to mean 0 and standard deviation 1. | Logistic regression trains more reliably when features share a scale. |
| `LogisticRegression` | scikit-learn | Linear classifier trained by minimising cross-entropy loss. | The baseline model. |
| `Pipeline` | scikit-learn | Chains preprocessing and a model into one object with `fit` and `predict`. | Guarantees the imputer and scaler learn from training data only. |
| `DummyClassifier` | scikit-learn | Predicts using a fixed rule, such as always the most common class. | Gives the floor that any real model must beat. |
| `accuracy_score`, `f1_score`, `precision_recall_fscore_support` | scikit-learn | Compute classification metrics from true and predicted labels. | Accuracy and macro-F1 are the headline numbers; per-class scores drive the error analysis. |
| `confusion_matrix` | scikit-learn | Counts each (true class, predicted class) pair. | Shows which skills are confused with each other. |
| `np.arccos`, `np.linalg.norm` | NumPy | Inverse cosine and vector length. | Compute the angle between two limb vectors. |
| `Dataset` | PyTorch | Base class that returns one example at a time by index. | `PoseDataset` returns a pose and its label, mirrored at random during training. |
| `DataLoader` | PyTorch | Groups a Dataset into batches and shuffles it. | Feeds batches of 256 to the training loop. |
| `nn.Module` | PyTorch | Base class for models; keeps track of their weights. | `SkillNet` is built on it. |
| `nn.Linear` | PyTorch | A layer of weighted sums. | The learned part of each layer. |
| `nn.ReLU`, `nn.Dropout` | PyTorch | Non-linear step, and random switching-off of units. | Let the network learn curved boundaries and reduce overfitting. |
| `nn.CrossEntropyLoss` | PyTorch | Softmax and cross-entropy in one step. | Standard loss for choosing one of several classes. It expects raw scores, so the model has no softmax. |
| `torch.optim.AdamW` | PyTorch | Optimiser that adapts the step size for each weight. | Works well with little tuning. |
| `loss.backward()`, `optimiser.step()`, `optimiser.zero_grad()` | PyTorch | Compute gradients, update weights, clear old gradients. | The core of the training loop. PyTorch adds gradients up, so they must be cleared for every batch. |
| `model.train()`, `model.eval()` | PyTorch | Switch dropout on and off. | Dropout must be off when measuring the model. |
| `torch.no_grad()` | PyTorch | Turns off gradient tracking. | Validation does not learn, so this saves time and memory. |
| `torch.manual_seed` | PyTorch | Fixes PyTorch's random numbers. | Makes a training run repeatable. |
| `DataFrame.rolling` | pandas | Computes a statistic over a moving window. | Averages probabilities over 15 frames in `ml/smooth.py`. |
