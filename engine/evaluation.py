"""Ordered prediction, five-class metrics, and confusion matrix export."""

from math import isfinite

import torch
from torch.nn import functional as F

from .files import write_csv


PROB_FIELDS = tuple(f"prob_{i}" for i in range(5))


@torch.inference_mode()
def infer(model, loader, rows, device, amp):
    model.eval()
    predictions = []
    loss_sum = 0.0
    for images, targets, sample_ids in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images.to(device, non_blocking=True))
            loss = F.cross_entropy(logits, targets.to(device, non_blocking=True), reduction="sum").item()
        probs = logits.float().softmax(1).cpu()
        if not isfinite(loss) or not torch.isfinite(probs).all():
            raise ValueError("Non-finite evaluation outputs")
        loss_sum += loss
        for sample_id, label, pred, prob in zip(sample_ids, targets.tolist(), probs.argmax(1).tolist(), probs.tolist()):
            row = rows[len(predictions)]
            if (sample_id, label) != (row["sample_id"], int(row["label"])):
                raise ValueError("Evaluation loader returned rows out of manifest order")
            predictions.append({**row, "pred_index": pred, **dict(zip(PROB_FIELDS, prob))})
    if len(predictions) != len(rows):
        raise ValueError("Evaluation did not return all samples")
    return predictions, loss_sum / len(rows)


def summarize(predictions, classes):
    """Summarize classification, class averages, and ordinal agreement."""
    total = len(predictions)
    if not total:
        raise ValueError("Cannot summarize empty predictions")

    matrix = [[0] * len(classes) for _ in classes]
    for row in predictions:
        label, pred = int(row["label"]), int(row["pred_index"])
        if label not in classes or pred not in classes:
            raise ValueError("Unknown label or prediction index")
        matrix[label][pred] += 1

    # Row totals count reference labels. Column totals count predictions.
    row_totals = [sum(row) for row in matrix]
    column_totals = [sum(column) for column in zip(*matrix)]
    per_class = []
    correct = 0
    for label, name in classes.items():
        true_positives = matrix[label][label]
        support = row_totals[label]
        predicted = column_totals[label]
        correct += true_positives
        per_class.append(
            dict(
                label=label,
                class_name=name,
                total=support,
                correct=true_positives,
                precision=true_positives / max(1, predicted),
                recall=true_positives / max(1, support),
                f1=2 * true_positives / max(1, support + predicted),
            )
        )

    # Macro averages give each class equal weight. Weighted averages use support.
    weighted = {
        f"weighted_{metric}": sum(row[metric] * row["total"] for row in per_class) / total
        for metric in ("precision", "f1")
    }
    macro = {
        f"macro_{metric}": sum(row[metric] for row in per_class) / len(classes)
        for metric in ("precision", "recall", "f1")
    }
    accuracy = correct / total
    chance_agreement = sum(a * b for a, b in zip(row_totals, column_totals)) / total**2
    kappa = (accuracy - chance_agreement) / (1 - chance_agreement) if chance_agreement < 1 else None

    # Measure disagreements by the absolute difference between ordered classes.
    counts_by_distance = [0] * len(classes)
    expected_penalty = 0
    for true_label, row in enumerate(matrix):
        for predicted_label, count in enumerate(row):
            distance = abs(true_label - predicted_label)
            counts_by_distance[distance] += count
            expected_penalty += distance**2 * row_totals[true_label] * column_totals[predicted_label]
    observed_penalty = sum(distance**2 * count for distance, count in enumerate(counts_by_distance))
    expected_penalty /= total
    quadratic_kappa = 1 - observed_penalty / expected_penalty if expected_penalty else None

    return dict(
        total=total,
        correct=correct,
        accuracy=accuracy,
        **weighted,
        **macro,
        cohen_kappa=kappa,
        quadratic_weighted_kappa=quadratic_kappa,
        counts_by_class_distance=counts_by_distance,
        confusion_matrix=matrix,
        per_class=per_class,
    )


def save_test(out, rows, metrics, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("sample_id", "filepath", "true_label", "pred_label", *PROB_FIELDS, "is_correct")
    records = [{**{key: row[key] for key in ("sample_id", "filepath", *PROB_FIELDS)},
                "true_label": int(row["label"]), "pred_label": int(row["pred_index"]),
                "is_correct": int(int(row["label"]) == int(row["pred_index"]))} for row in rows]
    write_csv(out / "test_predictions.csv", fields, records)
    write_csv(out / "test_per_class.csv", tuple(metrics["per_class"][0]), metrics["per_class"])
    labels = ("Band", "2 lobes", "3 lobes", "4 lobes", "≥5 lobes")
    matrix = metrics["confusion_matrix"]
    fields = ("true_class", *labels)
    counts = [dict(zip(fields, (label, *row))) for label, row in zip(labels, matrix)]
    write_csv(out / "confusion_matrix.csv", fields, counts)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set(xticks=range(5), yticks=range(5), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted class", ylabel="True class",
           title=f"{name} | Test {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    ax.tick_params(axis="x", labelrotation=25)
    peak = max(map(max, matrix))
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center", color="white" if count > peak / 2 else "black")
    fig.colorbar(image, ax=ax, label="Image count")
    fig.savefig(out / "confusion_matrix.png", dpi=300)
    plt.close(fig)
