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
    matrix = [[0] * len(classes) for _ in classes]
    for row in predictions:
        label, pred = int(row["label"]), int(row["pred_index"])
        if label not in classes or pred not in classes:
            raise ValueError("Unknown label or prediction index")
        matrix[label][pred] += 1
    per_class = []
    n = len(predictions)
    correct = 0
    for i, name in classes.items():
        tp, support, predicted = matrix[i][i], sum(matrix[i]), sum(row[i] for row in matrix)
        correct += tp
        per_class.append(dict(label=i, class_name=name, total=support, correct=tp,
                              precision=tp / max(1, predicted), recall=tp / max(1, support),
                              f1=2 * tp / max(1, support + predicted)))
    if not n:
        raise ValueError("Cannot summarize empty predictions")
    weighted = {f"weighted_{k}": sum(r[k] * r["total"] for r in per_class) / n for k in ("precision", "f1")}
    macro = {f"macro_{k}": sum(r[k] for r in per_class) / len(classes) for k in ("precision", "recall", "f1")}
    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(col) for col in zip(*matrix)]
    chance_agreement = sum(a * b for a, b in zip(row_totals, col_totals)) / n**2
    kappa = (correct / n - chance_agreement) / (1 - chance_agreement) if chance_agreement < 1 else None
    observed = sum((i - j)**2 * count for i, row in enumerate(matrix) for j, count in enumerate(row))
    expected = sum((i - j)**2 * a * b for i, a in enumerate(row_totals) for j, b in enumerate(col_totals)) / n
    qwk = 1 - observed / expected if expected else None
    return dict(total=n, correct=correct, accuracy=correct / n, **weighted, **macro,
                cohen_kappa=kappa, quadratic_weighted_kappa=qwk,
                confusion_matrix=matrix, per_class=per_class)


def save_test(out, rows, metrics, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("sample_id", "filepath", "true_label", "pred_label", *PROB_FIELDS, "is_correct", "sha256")
    records = [{**{key: row[key] for key in ("sample_id", "filepath", *PROB_FIELDS, "sha256")},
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
