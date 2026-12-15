"""Split possessions into train / validation / test BY MATCH, so no match appears in two splits.

Usage (run after build_possessions.py):
    python scripts/make_splits.py

    # custom options
    python scripts/make_splits.py --input data/processed/possessions.csv \
        --train 0.70 --validation 0.15 --seed 42

Outputs:
    data/splits/manifest.json                  match IDs per split + settings used
    data/splits/train_match_ids.csv            (and validation_ / test_)
    data/processed/train/possessions.csv       (and validation/ test/)

The same --seed and the same set of matches always give the same split, so every
teammate gets identical splits. Do not change the seed once the team starts modeling.
"""

import argparse
import csv
import json
import random
from pathlib import Path

SPLITS = ("train", "validation", "test")


def read_possessions(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames, rows


def assign_matches(match_ids, train_frac, val_frac, seed):
    """Shuffle match IDs deterministically and cut them into three groups."""
    ids = sorted(match_ids)              # sort first so the shuffle doesn't depend on file order
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_train = max(1, round(n * train_frac))
    n_val = max(1, round(n * val_frac))
    if n_train + n_val >= n:             # make sure test gets at least one match
        n_train = n - n_val - 1

    return {
        "train": sorted(ids[:n_train]),
        "validation": sorted(ids[n_train:n_train + n_val]),
        "test": sorted(ids[n_train + n_val:]),
    }


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/processed/possessions.csv")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--train", type=float, default=0.70, help="fraction of matches for train")
    parser.add_argument("--validation", type=float, default=0.15, help="fraction of matches for validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train <= 0 or args.validation <= 0 or args.train + args.validation >= 1:
        raise SystemExit("--train and --validation must be > 0 and sum to less than 1 (the rest is test).")

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"{input_path} not found. Run scripts/build_possessions.py first.")

    fieldnames, rows = read_possessions(input_path)
    match_ids = {row["match_id"] for row in rows}
    if len(match_ids) < 3:
        raise SystemExit(
            f"Only {len(match_ids)} match(es) in {input_path}; need at least 3 to split. "
            "Download more matches first."
        )

    assignment = assign_matches(match_ids, args.train, args.validation, args.seed)

    # Sanity check: no match in more than one split.
    seen = set()
    for split in SPLITS:
        overlap = seen & set(assignment[split])
        assert not overlap, f"match overlap between splits: {overlap}"
        seen |= set(assignment[split])

    split_of = {m: split for split in SPLITS for m in assignment[split]}
    rows_by_split = {split: [] for split in SPLITS}
    for row in rows:
        rows_by_split[split_of[row["match_id"]]].append(row)

    processed_dir = Path(args.processed_dir)
    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'split':<11}{'matches':>8}{'possessions':>13}{'shot rate':>11}")
    for split in SPLITS:
        split_rows = rows_by_split[split]
        write_csv(processed_dir / split / "possessions.csv", fieldnames, split_rows)
        write_csv(splits_dir / f"{split}_match_ids.csv", ["match_id"],
                  [{"match_id": m} for m in assignment[split]])
        shots = sum(int(r["label_shot"]) for r in split_rows)
        rate = shots / len(split_rows) if split_rows else 0
        print(f"{split:<11}{len(assignment[split]):>8}{len(split_rows):>13}{rate:>11.1%}")

    manifest = {
        "source": str(input_path),
        "seed": args.seed,
        "fractions": {"train": args.train, "validation": args.validation,
                      "test": round(1 - args.train - args.validation, 4)},
        "match_ids": assignment,
    }
    with open(splits_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {splits_dir / 'manifest.json'} and per-split files under {processed_dir}/")


if __name__ == "__main__":
    main()