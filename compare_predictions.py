"""Compare classifiers using paired predictions on a shared Test cohort."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from data.manifest import CLASSES
from engine.files import write_csv


def read_predictions(path):
    """Read the sample ID, reference label, and prediction columns from eval.py."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "true_label", "pred_label"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing prediction columns in {path}")
        for line, row in enumerate(reader, start=2):
            sample_id = (row["sample_id"] or "").strip()
            if not sample_id or sample_id in records:
                raise ValueError(f"Missing or repeated sample ID in {path} at row {line}")
            try:
                truth, prediction = int(row["true_label"]), int(row["pred_label"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid class index in {path} at row {line}") from error
            if truth not in CLASSES or prediction not in CLASSES:
                raise ValueError(f"Unknown class index in {path} at row {line}")
            records[sample_id] = truth, prediction
    if not records:
        raise ValueError(f"No predictions in {path}")
    return records


def paired_arrays(reference, baseline, name):
    """Align both models by sample ID and check that their labels agree."""
    if reference.keys() != baseline.keys():
        raise ValueError(f"{name} and the reference have different sample IDs")
    truth, reference_predictions = zip(*reference.values())
    baseline_truth, baseline_predictions = zip(*(baseline[key] for key in reference))
    if truth != baseline_truth:
        raise ValueError(f"{name} and the reference have different labels")
    return np.asarray(truth), np.asarray(reference_predictions), np.asarray(baseline_predictions)


def macro_f1(truth, predicted):
    """Compute five-class Macro-F1 for one vector or a batch of resamples."""
    predicted = np.atleast_2d(predicted)
    classes = len(CLASSES)
    cells = classes * truth + predicted
    offsets = (classes**2 * np.arange(len(predicted)))[:, None]
    counts = np.bincount((cells + offsets).ravel(), minlength=len(predicted) * classes**2)
    matrix = counts.reshape(len(predicted), classes, classes)
    true_positives = np.diagonal(matrix, axis1=1, axis2=2)
    denominator = matrix.sum(axis=1) + matrix.sum(axis=2)
    per_class = np.divide(
        2 * true_positives,
        denominator,
        out=np.zeros_like(true_positives, dtype=float),
        where=denominator > 0,
    )
    return per_class.mean(axis=1)


def permutation_p_value(truth, reference, baseline, observed, iterations, rng):
    """Estimate the two-sided null probability by swapping predictions in pairs."""
    extreme = 0
    for start in range(0, iterations, 128):
        count = min(128, iterations - start)
        swapping = rng.random((count, len(truth))) < 0.5
        reference_permuted = np.where(swapping, baseline, reference)
        baseline_permuted = np.where(swapping, reference, baseline)
        differences = macro_f1(truth, reference_permuted) - macro_f1(truth, baseline_permuted)
        extreme += np.count_nonzero(np.abs(differences) >= abs(observed) - 1e-12)
    return (int(extreme) + 1) / (iterations + 1)


def bootstrap_intervals(truth, reference, baseline, iterations, rng):
    """Compute paired percentile intervals while retaining each label's support."""
    class_indices = [np.flatnonzero(truth == label) for label in CLASSES]
    reference_correct = reference == truth
    baseline_correct = baseline == truth
    accuracy_differences = np.empty(iterations)
    f1_differences = np.empty(iterations)

    for start in range(0, iterations, 128):
        stop = min(start + 128, iterations)
        # Apply the same resampled indices to both models in every draw.
        draws = np.concatenate(
            [rng.choice(indices, (stop - start, len(indices)), replace=True)
             for indices in class_indices if len(indices)],
            axis=1,
        )
        accuracy_differences[start:stop] = (
            reference_correct[draws].mean(axis=1) - baseline_correct[draws].mean(axis=1)
        )
        f1_differences[start:stop] = (
            macro_f1(truth[draws], reference[draws]) - macro_f1(truth[draws], baseline[draws])
        )

    accuracy_interval = np.quantile(100 * accuracy_differences, (0.025, 0.975))
    f1_interval = np.quantile(100 * f1_differences, (0.025, 0.975))
    return accuracy_interval, f1_interval


def compare(truth, reference, baseline, name, iterations, seed):
    """Report signed effect sizes, confidence intervals, and paired p values."""
    reference_correct = reference == truth
    baseline_correct = baseline == truth
    reference_only = int(np.count_nonzero(reference_correct & ~baseline_correct))
    baseline_only = int(np.count_nonzero(baseline_correct & ~reference_correct))
    disagreements = reference_only + baseline_only
    accuracy_p = 1.0
    if disagreements:
        accuracy_p = binomtest(reference_only, disagreements, p=0.5, alternative="two-sided").pvalue

    f1_difference = (macro_f1(truth, reference) - macro_f1(truth, baseline)).item()
    rng = np.random.default_rng(seed)
    f1_p = permutation_p_value(truth, reference, baseline, f1_difference, iterations, rng)
    accuracy_ci, f1_ci = bootstrap_intervals(truth, reference, baseline, iterations, rng)

    return {
        "baseline": name,
        "samples": len(truth),
        "reference_only_correct": reference_only,
        "baseline_only_correct": baseline_only,
        "delta_accuracy_pp": 100 * (reference_only - baseline_only) / len(truth),
        "accuracy_ci_low_pp": accuracy_ci[0],
        "accuracy_ci_high_pp": accuracy_ci[1],
        "accuracy_p_mcnemar": accuracy_p,
        "accuracy_p_holm": None,
        "delta_macro_f1_pp": 100 * f1_difference,
        "macro_f1_ci_low_pp": f1_ci[0],
        "macro_f1_ci_high_pp": f1_ci[1],
        "macro_f1_p_permutation": f1_p,
        "macro_f1_p_holm": None,
    }


def adjust_p_values(rows, raw_key, adjusted_key):
    """Apply Holm's step-down adjustment within one family of comparisons."""
    adjusted = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda item: item[raw_key])):
        adjusted = max(adjusted, (len(rows) - rank) * row[raw_key])
        row[adjusted_key] = min(1.0, adjusted)


def parse_baseline(value):
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use NAME=CSV for each baseline.")
    return name.strip(), Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Reference prediction CSV.")
    parser.add_argument("--baseline", required=True, action="append", type=parse_baseline, metavar="NAME=CSV")
    parser.add_argument("--output", required=True, type=Path, help="New comparison CSV.")
    parser.add_argument("--iterations", type=int, default=10_000, help="Draws per permutation and bootstrap analysis.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 1 or args.seed < 0:
        parser.error("--iterations must be positive and --seed must be nonnegative.")
    if len({name for name, _ in args.baseline}) != len(args.baseline):
        parser.error("Baseline names must be unique.")
    if args.output.exists():
        raise FileExistsError(f"Comparison output already exists: {args.output}")

    reference = read_predictions(args.reference)
    rows = []
    for name, path in args.baseline:
        truth, reference_labels, baseline_labels = paired_arrays(reference, read_predictions(path), name)
        rows.append(compare(truth, reference_labels, baseline_labels, name, args.iterations, args.seed))
    adjust_p_values(rows, "accuracy_p_mcnemar", "accuracy_p_holm")
    adjust_p_values(rows, "macro_f1_p_permutation", "macro_f1_p_holm")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, tuple(rows[0]), rows)
    print(f"Saved {len(rows)} paired comparisons: {args.output}")


if __name__ == "__main__":
    main()
