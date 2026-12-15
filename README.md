# ML Project: Predicting Whether a Possession Will End in a Shot

## Overview

This project aims to build a machine learning model that predicts whether a possession in a soccer match will end in a shot before the final action occurs. The target variable is binary: a possession either results in a shot or it does not. This is a supervised classification problem, and the project focuses on using event-level soccer data to derive possession-level features that capture progression, possession control, and attacking movement.

The dataset used for this project is StatsBomb Open Data, which contains event-level tracking information from professional soccer matches. The goal is to use this data to create a model that can identify patterns in possession sequences that lead to shot opportunities, while avoiding data leakage and evaluating performance in a realistic setting.

---

## 1. Project Objective

The main objective of this project is to predict whether a possession, excluding the final event, will end in a shot. This is a useful problem because it helps analysts and coaches better understand which characteristics of possession sequences are most associated with shot creation. In practice, this type of model can help assess attacking patterns, identify tactical tendencies, and support scouting and match analysis.

The project is framed as a binary classification task:

- Label 1: the possession results in a shot
- Label 0: the possession does not result in a shot

The model should use only information available before the final action of the possession, so it does not benefit from seeing the shot itself. This is important because otherwise the model would be learning from the outcome it is trying to predict.

---

## 2. Dataset and Data Source

### 2.1 StatsBomb Open Data

The project uses StatsBomb Open Data, a publicly available collection of event-level soccer match data. The data includes information about passes, carries, shots, fouls, set pieces, and other match events. Each event is timestamped and associated with a match, team, minute, and location on the pitch.

The dataset is available here:

- https://github.com/hudl/open-data

This source is useful because it provides a clean, open dataset that can be used for soccer analytics and machine learning research.

### 2.2 Why This Data Is Appropriate

The project requires data that captures the progression of possessions over time, not just final outcomes. StatsBomb Open Data is appropriate because it includes enough event detail to reconstruct possession chains and derive features such as:

- pass count within a possession
- possession duration
- distance traveled toward the opponent's goal
- event sequence progression
- zones on the pitch where actions occur
- possession start and end locations

These features are important for predicting whether a possession ends in a shot while still being interpretable from a soccer analytics perspective.

---

## 3. Data Import and Setup

### 3.1 Project Environment

Before modeling, the project should set up a Python environment with the required libraries. At minimum, the workflow will likely use:

- pandas
- numpy
- scikit-learn
- imbalanced-learn (for SMOTE)
- matplotlib and seaborn (for visualization)
- tqdm (optional for progress)

A typical environment could be created with:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

### 3.2 Loading the Data

StatsBomb Open Data is typically stored in JSON files. The data is organized by event files, and each file contains information for a match or a set of matches. The first step is to load the relevant event files into Python using pandas and Python's JSON handling.

A typical workflow looks like this:

```python
import json
import pandas as pd

with open('path/to/match_events.json') as f:
    data = json.load(f)

# Convert to a DataFrame for easier processing

df = pd.json_normalize(data)
print(df.head())
```

In practice, the project may involve iterating over several match files and combining them into a single dataframe. Each file should be checked for the expected schema so that all event columns align before merging.

### 3.3 Important Data Structure Considerations

StatsBomb event data includes a mix of dataset fields, and some columns may be nested or missing depending on the event type. For example:

- pass events contain pass-related metadata
- shots contain shot location and outcome information
- carries may indicate carry progression
- fouls and set pieces may include specific event detail metadata

Because the project is about possessions, not individual events, the raw events must be grouped and transformed into possession-level observations. This is a major step in the pipeline and requires careful handling of the event sequence.

---

## 4. Data Preprocessing and Feature Engineering

### 4.1 Defining a Possession

The core unit of analysis in this project is a possession, not a single event. A possession is a sequence of events in which one team maintains control of the ball before the ball is lost or the sequence ends. To prepare the data for modeling, we need to identify possession boundaries and group together the events associated with each possession.

The process will likely include:

- identifying each team's possession sequences
- grouping events by possession ID or a constructed possession identifier
- discarding or separating terminal events that directly indicate the final outcome
- storing the sequence of events that occurred before a shot or turnover

### 4.2 Event-Level to Possession-Level Transformation

Raw match events are not directly suitable for a model because the model needs one row per possession. We will convert the event-level data into a possession-level dataset by aggregating relevant event statistics for each possession.

Features should be computed for each possession, such as:

- number of passes
- possession duration in seconds
- number of touches
- ball progression distance
- start x/y position
- end x/y position
- whether the possession entered the final third
- whether the possession crossed into dangerous areas
- play pattern or event type distribution

This approach allows the model to learn patterns like "longer possessions from the right side with multiple progressive passes are more likely to end in a shot" rather than relying on only the final event.

### 4.3 Feature Engineering Example

Some of the most useful features to compute are:

```python
# Example idea for possession aggregation
possession_features = {
    'pass_count': 'count',
    'duration_seconds': 'max',
    'start_x': 'first',
    'start_y': 'first',
    'end_x': 'last',
    'end_y': 'last',
    'distance_to_goal': 'sum',
    'progressive_actions': 'sum',
    'final_third_entries': 'sum',
    'touches': 'count'
}
```

The actual implementation will depend on the cleaned event schema and how the possession boundaries are defined, but the goal is the same: create a compact set of features that summarize the attacking progression of a possession.

### 4.4 Excluding the Final Action

This is a crucial modeling decision. If the final action is a shot, then including that event in the possession features would make the target almost directly observable. That would leak information and inflate model performance. To avoid this, the model should be trained only on possession features computed from events prior to the shot or final outcome.

In other words:

- if a possession ends with a shot, we still include the possession sequence up to but not including the shot itself
- if a possession ends without a shot, we include all events leading up to the final turnover or stoppage

This preserves the integrity of the prediction task.

---

## 5. Train/Test Split and Leakage Prevention

### 5.1 Why Match-Level Splitting Matters

One common mistake in sports analytics is accidentally leaking information between matches. If the same match appears in both training and testing data, the model may learn team-specific patterns and memorize match conditions. This leads to overly optimistic results that do not generalize to new matches.

To reduce this risk, the train/test split should be done by match, not by possession. In practice:

- assign all possessions from a given match to either the training set or testing set
- do not split possessions from the same match across both sets
- use match IDs as the grouping key for validation

### 5.2 Recommended Validation Strategy

The first model should use a clear and simple validation setup:

1. Split by match ID into training and testing groups
2. Fit preprocessing steps on the training data only
3. Apply the same transformation to the test data
4. Evaluate performance on the held-out test set

This ensures that the model is evaluated on truly unseen matches, which is much more realistic than random possession-level splits.

### 5.3 Grouped Cross-Validation

For tuning and model selection, a stronger approach is to use grouped cross-validation. This means the folds are created by match, not by individual possessions. This is especially important because possessions from the same match are not independent observations.

This is a good design for a first model and for the final evaluation pipeline:

```python
from sklearn.model_selection import GroupKFold

X = possession_features
y = possession_labels
groups = match_ids

cv = GroupKFold(n_splits=5)
```

This ensures that each fold contains different matches and avoids leakage from within-match patterns.

---

## 6. Model Validation for the First Model

The first model should be evaluated on a properly separated test set. The evaluation should not only indicate whether the model is accurate, but also whether it is useful in a real-world sense.

### 6.1 Suggested Metrics

For this project, the following metrics should be reported:

- ROC-AUC: measures how well the model ranks possessions by shot likelihood
- PR-AUC: often more informative under severe imbalance
- F1 score: useful for evaluating the shot class specifically
- Precision and recall: help understand the tradeoff between false alarms and missed shot opportunities
- Confusion matrix: helps interpret model mistakes

### 6.2 Why Accuracy Is Not Enough

Accuracy can be misleading in imbalanced data because a model can achieve high accuracy by predicting the majority class almost all the time. For this project, the focus should be on model quality for the minority class (shot possessions). That is why PR-AUC and F1 are especially important metrics for the first validation step.

### 6.3 Baseline Validation Workflow

A typical validation workflow for the first model would be:

```python
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

# Train model on training set
model.fit(X_train, y_train)

# Predict on test set
probs = model.predict_proba(X_test)[:, 1]
preds = model.predict(X_test)

roc_auc = roc_auc_score(y_test, probs)
pr_auc = average_precision_score(y_test, probs)
f1 = f1_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)

print(f'ROC-AUC: {roc_auc}')
print(f'PR-AUC: {pr_auc}')
print(f'F1: {f1}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
```

This provides the first evidence that the model is learning something relevant rather than just predicting the majority class.

---

## 7. Interpretation and Project Value

Once the baseline logistic regression model is working, the results should be interpreted from both a modeling and soccer analytics standpoint. Logistic regression is especially useful because the coefficients can help explain which features are associated with increased or decreased shot likelihood.

Examples of questions the model may help answer:

- Are possessions that move the ball quickly into the final third more likely to lead to a shot?
- Does possession duration increase or decrease shot likelihood?
- Are events in specific pitch zones strongly associated with shot creation?
- Do longer passing sequences produce more shot opportunities, or do shorter direct attacks matter more?

This kind of interpretation is valuable because the model is not only predicting outcomes; it is also helping identify patterns in possession behavior that are associated with attacking danger.

---

## 8. Implementation Plan for the First Model

The first stage of the project should be straightforward and focused:

1. Download and inspect StatsBomb Open Data
2. Load event files into a dataframe
3. Define possession boundaries and create possession-level labels
4. Engineer possession-level features
5. Split data by match ID into train and test sets
6. Build a preprocessing pipeline and logistic regression classifier
7. Evaluate using ROC-AUC, PR-AUC, and F1 score
8. Inspect coefficients and feature importance for interpretation
9. Document the results and refine the feature set before moving to more advanced models

This baseline will serve as the foundation for later comparison with more complex models such as Random Forests and Gradient Boosting. It also provides a clear proof of concept before expanding the pipeline.

---

## 9. Expected Outcome

By the end of the first model iteration, the project should have a working logistic regression baseline that:

- ingests StatsBomb event data
- transforms event sequences into possession-level observations
- avoids leakage by splitting by match
- predicts whether a possession is likely to end in a shot
- is evaluated using class-appropriate metrics
- produces interpretable insights into possession features associated with shot creation

This is an appropriate first milestone because it establishes the data pipeline, model logic, and evaluation process before moving to more complex modeling steps.

---
## Repository Structure

- `/data/`: Data directory (see `data/README.md` for layout and split strategy)
- `/data/README.md`: Data source, folder layout, split rules, and download workflow
- `/data/raw/`: Local-only raw StatsBomb event JSON (not tracked in Git)
- `/data/processed/`: Possession tables; train/validation/test splits are regenerated locally by the scripts
- `/data/splits/manifest.json`: Match IDs assigned to each split, plus the seed and fractions used
- `/data/splits/{train,validation,test}_match_ids.csv`: Match IDs in each split
- `/scripts/`: Data pipeline and modeling scripts
- `/scripts/download_statsbomb_subset.py`: Downloads a subset of StatsBomb Open Data matches
- `/scripts/build_possessions.py`: Groups events into one row per possession and labels whether it had a shot
- `/scripts/make_splits.py`: Splits possessions into train/validation/test by match ID (70/15/15, seed 42)
- `/scripts/train_baseline.py`: Trains majority-class, logistic regression, and random forest models; saves metrics and figures
- `/figures/`: Plots used in the midterm report (EDA, PR curve, confusion matrix, feature importance)
- `/results/metrics.json`: Validation and test metrics for all models
- `/requirements.txt`: Python dependencies

## Reproducing the Results

```bash
pip install -r requirements.txt
python scripts/download_statsbomb_subset.py --competition-id 2 --season-id 27 --limit 50 --output-dir data/raw/statsbomb-open-data
python scripts/build_possessions.py
python scripts/make_splits.py
python scripts/train_baseline.py
```
