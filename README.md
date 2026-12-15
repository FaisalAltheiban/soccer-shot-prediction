# Soccer Shot Prediction

Predicting whether a soccer possession will end in a shot, using only what is known when the possession starts: where it started, when, and how (corner, counter, throw-in, etc.).

Group project for CS 4641 Machine Learning at Georgia Tech (Fall 2026).

## Data

[StatsBomb Open Data](https://github.com/hudl/open-data): 50 Premier League 2015/16 matches, turned into 9,300 possessions. About 12% of possessions end in a shot.

## Method

- **Features:** start location (x, y), distance and angle to goal, minute, period, and play pattern.
- **No leakage:** train / validation / test are split by match (35 / 8 / 7 matches), so no match appears in two splits. Features that summarize the whole possession (pass count, duration) are left out because they include the shot itself.
- **Class imbalance:** class_weight="balanced" for every model.
- **Models:** majority baseline, Logistic Regression, Random Forest, and Gradient Boosting (HistGradientBoostingClassifier, tuned on validation: learning rate 0.03, max depth 3).
- **Evaluation:** PR-AUC as the main metric, since accuracy is misleading when only 12% are shots. The decision threshold is picked on validation to maximize F1.

## Results (test set)

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Majority baseline | 0.120 | 0.500 | 0.000 |
| Logistic Regression | 0.266 | 0.676 | 0.314 |
| Random Forest | 0.312 | 0.678 | 0.316 |
| Gradient Boosting | 0.316 | 0.687 | 0.310 |

All three models beat the baseline by more than 2x on PR-AUC, but they are close to each other. With only about 156 test shots, the differences between them are too small to call a winner. The main limit is the features: the models only know how a possession started, not what happened during it.

![Precision-recall curves](figures/precisionRecall.png)

## How to run

```
pip install -r requirements.txt
python scripts/download_statsbomb_subset.py --competition-id 2 --season-id 27 --limit 50 --output-dir data/raw/statsbomb-open-data
python scripts/build_possessions.py
python scripts/make_splits.py
python scripts/train_baseline.py
python scripts/train_gradient_boosting.py
```

## Files

- `scripts/download_statsbomb_subset.py`: download the matches
- `scripts/build_possessions.py`: turn raw events into one row per possession
- `scripts/make_splits.py`: split by match into train / validation / test
- `scripts/train_baseline.py`: baseline, Logistic Regression, Random Forest
- `scripts/train_gradient_boosting.py`: tune Gradient Boosting and compare all three models
- `results/`: metrics as JSON
- `figures/`: plots

## Team

Avash Bhattachan, Miles Butler, Omar Kanteh, Faisal Altheiban.

My part: the Gradient Boosting model (code, tuning, results and comparison figure), the Gantt chart, and the midterm report.
