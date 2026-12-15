"""Turn raw StatsBomb event JSON into one row per possession, labeled by whether it had a shot.

Usage:
    python scripts/build_possessions.py \
        --input-dir data/raw/statsbomb-open-data \
        --output data/processed/possessions.csv

Reads every events JSON file under --input-dir (recursively). Each file is one match;
the match_id is taken from the filename (e.g. events/22912.json -> 22912).

Output columns (one row per possession):
    match_id, possession, team_id, team_name, period, play_pattern,
    start_minute, start_second, duration_s, start_x, start_y,
    n_events, n_passes, n_carries, label_shot

label_shot = 1 if the team in possession took at least one shot during the possession.

NOTE ON LEAKAGE: the descriptive columns here (n_events, n_passes, duration_s, ...)
are computed over the WHOLE possession, including the shot and anything after it.
They are fine for exploring the data but should not be used as model features as-is.
Feature building (step 3) should only use events before the shot / a cutoff point.
"""

import argparse
import csv
import json
from pathlib import Path

# Admin / non-play events that carry a possession number but aren't part of play.
SKIP_TYPES = {
    "Starting XI", "Half Start", "Half End", "Substitution", "Tactical Shift",
    "Injury Stoppage", "Player On", "Player Off", "Referee Ball-Drop",
}

# Period 5 is the penalty shootout; those aren't real possessions.
SHOOTOUT_PERIOD = 5

FIELDS = [
    "match_id", "possession", "team_id", "team_name", "period", "play_pattern",
    "start_minute", "start_second", "duration_s", "start_x", "start_y",
    "n_events", "n_passes", "n_carries", "label_shot",
]


def timestamp_to_seconds(ts):
    """'00:12:34.567' -> 754.567 (StatsBomb timestamps restart each period)."""
    hours, minutes, seconds = ts.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def load_events(path):
    """Return the event list if this file looks like a StatsBomb events file, else None."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict) and "possession" in data[0]:
        return data
    return None  # matches.json, competitions.json, lineups, etc.


def build_possessions(match_id, events):
    """Group one match's events by possession number and summarize each group."""
    groups = {}
    for event in events:
        if event["type"]["name"] in SKIP_TYPES or event["period"] == SHOOTOUT_PERIOD:
            continue
        groups.setdefault(event["possession"], []).append(event)

    rows = []
    for possession_id in sorted(groups):
        evs = sorted(groups[possession_id], key=lambda e: e["index"])
        first, last = evs[0], evs[-1]
        team = first["possession_team"]

        # Start location = first event that actually has one.
        start_loc = next((e["location"] for e in evs if "location" in e), [None, None])

        type_names = [e["type"]["name"] for e in evs]
        took_shot = any(
            e["type"]["name"] == "Shot" and e["team"]["id"] == team["id"] for e in evs
        )

        rows.append({
            "match_id": match_id,
            "possession": possession_id,
            "team_id": team["id"],
            "team_name": team["name"],
            "period": first["period"],
            "play_pattern": first["play_pattern"]["name"],
            "start_minute": first["minute"],
            "start_second": first["second"],
            "duration_s": round(
                timestamp_to_seconds(last["timestamp"]) - timestamp_to_seconds(first["timestamp"]), 3
            ),
            "start_x": start_loc[0],
            "start_y": start_loc[1],
            "n_events": len(evs),
            "n_passes": type_names.count("Pass"),
            "n_carries": type_names.count("Carry"),
            "label_shot": int(took_shot),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", default="data/raw/statsbomb-open-data")
    parser.add_argument("--output", default="data/processed/possessions.csv")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    all_rows = []
    n_matches = 0
    for path in sorted(input_dir.rglob("*.json")):
        events = load_events(path)
        if events is None:
            continue
        match_id = int(path.stem) if path.stem.isdigit() else path.stem
        all_rows.extend(build_possessions(match_id, events))
        n_matches += 1

    if n_matches == 0:
        raise SystemExit(f"No StatsBomb events files found under {input_dir}. Run the download script first.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    n_shot = sum(r["label_shot"] for r in all_rows)
    print(f"Matches: {n_matches}")
    print(f"Possessions: {len(all_rows)}")
    print(f"With a shot: {n_shot} ({n_shot / max(len(all_rows), 1):.1%})")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()