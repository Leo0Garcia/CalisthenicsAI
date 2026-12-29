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
