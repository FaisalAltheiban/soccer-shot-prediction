#!/usr/bin/env python3
"""Download a small StatsBomb Open Data subset for local development.

This script intentionally downloads only a small number of matches instead of the
entire public StatsBomb archive. That keeps the project practical for local work
while preserving the correct train/validation/test split logic.
"""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = "https://raw.githubusercontent.com/hudl/open-data/master/data"


def fetch_json(url: str):
    with urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url) as response:
        data = response.read()
    destination.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description="Download a small StatsBomb Open Data subset")
    parser.add_argument("--competition-id", type=int, required=True, help="StatsBomb competition ID")
    parser.add_argument("--season-id", type=int, required=True, help="StatsBomb season ID")
    parser.add_argument("--limit", type=int, default=5, help="Number of matches to download")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/statsbomb-open-data",
        help="Local directory for the downloaded data",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    competitions_url = f"{ROOT}/competitions.json"
    competitions = fetch_json(competitions_url)
    valid = [c for c in competitions if c["competition_id"] == args.competition_id and c["season_id"] == args.season_id]
    if not valid:
        raise ValueError(
            f"No StatsBomb record found for competition_id={args.competition_id} and season_id={args.season_id}. "
            "Check the IDs in data/competitions.json."
        )

    matches_url = f"{ROOT}/matches/{args.competition_id}/{args.season_id}.json"
    matches = fetch_json(matches_url)
    selected_matches = matches[: max(1, args.limit)]

    match_meta_path = output_dir / "matches.json"
    match_meta_path.write_text(json.dumps(selected_matches, indent=2))

    events_dir = output_dir / "events"
    for match in selected_matches:
        match_id = match["match_id"]
        event_url = f"{ROOT}/events/{match_id}.json"
        download_file(event_url, events_dir / f"{match_id}.json")

    print(f"Downloaded {len(selected_matches)} matches for competition {args.competition_id}, season {args.season_id}")
    print(f"Local files saved to: {output_dir}")


if __name__ == "__main__":
    main()
