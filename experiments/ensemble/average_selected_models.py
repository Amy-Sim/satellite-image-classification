"""Average zigzag scores from selected kiln submissions by image ID."""
import argparse
import csv
import math
from pathlib import Path


def read_scores(path):
    scores = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["index", "score"]:
            raise ValueError(f"Expected index,score columns in {path}")
        for row in reader:
            image_id = row["index"]
            score = float(row["score"])
            if not image_id or image_id in scores or not 0 <= score <= 1:
                raise ValueError(f"Invalid or duplicate prediction for {image_id!r} in {path}")
            scores[image_id] = score
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--method", choices=("probability", "logit"), default="probability")
    parser.add_argument("--weights", help="Comma-separated weights in input order")
    args = parser.parse_args()
    if len(set(path.resolve() for path in args.inputs)) != len(args.inputs):
        parser.error("Provide each model file once.")
    if len(args.inputs) < 2:
        parser.error("Provide predictions from at least two models.")

    weights = None
    if args.weights is not None:
        try:
            weights = [float(value) for value in args.weights.split(",")]
        except ValueError:
            parser.error("Weights must be comma-separated numbers.")
        if (len(weights) != len(args.inputs)
                or any(not math.isfinite(weight) or not 0 <= weight <= 1 for weight in weights)
                or not math.isclose(math.fsum(weights), 1)):
            parser.error("Provide one nonnegative weight per input, summing to one.")

    predictions = [read_scores(path) for path in args.inputs]
    expected_ids = predictions[0].keys()
    for path, scores in zip(args.inputs, predictions):
        if len(scores) != 724 or scores.keys() != expected_ids:
            raise ValueError(f"{path} must cover the same 724 test IDs as the other inputs.")

    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "score"])
        for image_id in sorted(expected_ids):
            values = [scores[image_id] for scores in predictions]
            if args.method == "logit":
                clipped = [min(max(value, 1e-6), 1 - 1e-6) for value in values]
                values = [math.log(value / (1 - value)) for value in clipped]
            if weights is None:
                mean = math.fsum(values) / len(values)
            else:
                mean = math.fsum(weight * value for weight, value in zip(weights, values))
            if args.method == "logit":
                mean = 1 / (1 + math.exp(-mean))
            writer.writerow([image_id, f"{mean:.12g}"])
    print(f"Wrote {len(expected_ids)} averaged predictions to {args.output}")


if __name__ == "__main__":
    main()
