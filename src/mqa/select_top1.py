from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


PREDICTION_COLUMNS = ("pred_tm_score", "predicted_global_lddt", "global_lddt")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Select the highest-scoring candidate for each target.")
    parser.add_argument("--predictions", type=Path, required=True, help="Per-model predictions CSV")
    parser.add_argument("--output", type=Path, required=True, help="Path to the Top-1 CSV")
    parser.add_argument("--score-column", choices=PREDICTION_COLUMNS,
                        help="Column containing the predicted score")
    args = parser.parse_args(argv)
    if args.predictions.resolve() == args.output.resolve():
        parser.error("--output must be different from --predictions")

    best_rows: dict[str, dict[str, str]] = {}
    best_ranks: dict[str, tuple[float, str]] = {}
    seen: set[tuple[str, str]] = set()
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {"target", "decoy"}.issubset(fields):
            parser.error("Predictions must have unique column names including target and decoy")
        score_column = args.score_column
        if score_column is None:
            matching = [column for column in PREDICTION_COLUMNS if column in fields]
            if len(matching) != 1:
                parser.error("Could not identify one prediction column. Set --score-column.")
            score_column = matching[0]
        elif score_column not in fields:
            parser.error(f"Score column {score_column!r} was not found")

        for row in reader:
            if None in row or any(value is None for value in row.values()):
                parser.error(f"Unexpected number of columns on line {reader.line_num}")
            target = (row.get("target") or "").strip()
            decoy = (row.get("decoy") or "").strip()
            if not target or not decoy:
                parser.error(f"Missing target or decoy on line {reader.line_num}")
            key = (target, decoy)
            if key in seen:
                parser.error(f"Duplicate candidate {target}/{decoy} on line {reader.line_num}")
            seen.add(key)
            try:
                score = float(row.get(score_column) or "")
            except ValueError:
                parser.error(f"Invalid {score_column} on line {reader.line_num}")
            if not math.isfinite(score):
                parser.error(f"Non-finite {score_column} on line {reader.line_num}")
            rank = (-score, decoy)
            if target not in best_ranks or rank < best_ranks[target]:
                best_ranks[target] = rank
                best_rows[target] = row

    if not best_rows:
        parser.error("No candidate models were found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(best_rows[target] for target in sorted(best_rows))
    print(f"Wrote one Top-1 model for each of {len(best_rows)} targets to {args.output}")


if __name__ == "__main__":
    main()
