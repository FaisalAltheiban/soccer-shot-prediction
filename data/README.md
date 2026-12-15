# Data Directory

This project uses StatsBomb Open Data as the source dataset for possession-level shot prediction.

## Source

- Repository: https://github.com/hudl/open-data
- License and usage notes: follow the StatsBomb Open Data terms and conditions in the upstream project

## Folder Layout

```text
data/
├── README.md
├── raw/
│   └── statsbomb-open-data/        # local-only working copy of selected StatsBomb JSON files
├── processed/
│   ├── train/                       # model training set; match-level split only
│   ├── validation/                 # tuning / early stopping set; no match overlap with train
│   └── test/                       # final held-out test set; no match overlap with train or validation
└── splits/
    └── manifest.json               # optional metadata describing the assigned match IDs per split
```

## Split Strategy

The data should be split by match ID, not by individual possession. This prevents leakage from multiple possessions belonging to the same match appearing in both training and evaluation data.

Recommended split:

- Train: majority of matches
- Validation: model selection / tuning
- Test: final evaluation only

The final working data should look like this:

- `data/processed/train/*.parquet` or `*.csv`
- `data/processed/validation/*.parquet` or `*.csv`
- `data/processed/test/*.parquet` or `*.csv`

The split should always be created from match IDs, and each file should include a `match_id` column so the grouping rule is explicit.

## Raw Data Handling

The raw StatsBomb event files are intentionally not stored in Git. They are large and not necessary to keep in version control. Instead, the team should download a small development subset locally and keep only the processed split files that are required for modeling.

For local development, we should begin with a small subset of matches from one competition/season, then expand as needed.

## Local Download Workflow

Use the project script below to download a small subset of matches for testing:

```bash
python scripts/download_statsbomb_subset.py --competition-id 16 --season-id 4 --limit 5 --output-dir data/raw/statsbomb-open-data
```

This command downloads the first five matches for Champions League 2018/2019 as a lightweight working set. The exact `competition_id` and `season_id` can be checked in the StatsBomb competitions file.

## Naming Conventions

Use descriptive names such as:

- `train_match_ids.csv`
- `validation_match_ids.csv`
- `test_match_ids.csv`
- `possession_features_train.parquet`
- `possession_features_validation.parquet`
- `possession_features_test.parquet`

This makes it easy for all team members to understand which data belongs to each phase of model development.
