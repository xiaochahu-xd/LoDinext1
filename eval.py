"""Evaluate a LoDiNeXt checkpoint and export five-class predictions and metrics."""

import argparse
from math import isfinite
from pathlib import Path

import torch
from torch.nn import functional as F

from data.dataset import make_loader
from data.manifest import CLASSES, load_config, read_manifest
from engine.files import write_csv, write_json
from models.lodinext import build_model


PROB_FIELDS = tuple(f"prob_{i}" for i in range(5))


@torch.inference_mode()
def infer(model, loader, rows, device, amp):
    """Evaluate labeled images in manifest order and retain each class probability."""
    model.eval()
    predictions = []
    loss_sum = 0.0
    for images, targets, sample_ids in loader:
        images = images.to(device, non_blocking=True)
        device_targets = targets.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            batch_loss = F.cross_entropy(logits, device_targets, reduction="sum").item()

        probabilities = logits.float().softmax(dim=1).cpu()
        if not isfinite(batch_loss) or not torch.isfinite(probabilities).all():
            raise ValueError("Non-finite evaluation outputs")
        loss_sum += batch_loss

        true_labels = targets.tolist()
        predicted_labels = probabilities.argmax(dim=1).tolist()
        for sample_id, true_label, predicted_label, scores in zip(
            sample_ids, true_labels, predicted_labels, probabilities.tolist()
        ):
            row = rows[len(predictions)]
            if (sample_id, true_label) != (row["sample_id"], int(row["label"])):
                raise ValueError("Evaluation loader returned rows out of manifest order")
            prediction = dict(row, pred_index=predicted_label)
            prediction.update(zip(PROB_FIELDS, scores))
            predictions.append(prediction)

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


def plot_confusion_matrix(path, matrix, labels, title):
    """Draw counts with reference classes on rows and predictions on columns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    image = axes.imshow(matrix, cmap="Blues", vmin=0)
    ticks = range(len(labels))
    axes.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted class",
        ylabel="True class",
        title=title,
    )
    axes.tick_params(axis="x", labelrotation=25)
    peak = max(map(max, matrix))
    for true_label, row in enumerate(matrix):
        for predicted_label, count in enumerate(row):
            color = "white" if count > peak / 2 else "black"
            axes.text(predicted_label, true_label, str(count), ha="center", va="center", color=color)
    figure.colorbar(image, ax=axes, label="Image count")
    figure.savefig(path, dpi=300)
    plt.close(figure)


def save_test(output_dir, predictions, metrics, model_name):
    """Export the image-level predictions, per-class table, and confusion matrix."""
    prediction_columns = ("sample_id", "filepath", "true_label", "pred_label", *PROB_FIELDS, "is_correct")
    records = []
    for prediction in predictions:
        true_label = int(prediction["label"])
        predicted_label = int(prediction["pred_index"])
        record = {
            "sample_id": prediction["sample_id"],
            "filepath": prediction["filepath"],
            "true_label": true_label,
            "pred_label": predicted_label,
            "is_correct": int(true_label == predicted_label),
        }
        for column in PROB_FIELDS:
            record[column] = prediction[column]
        records.append(record)
    write_csv(output_dir / "test_predictions.csv", prediction_columns, records)

    per_class = metrics["per_class"]
    write_csv(output_dir / "test_per_class.csv", tuple(per_class[0]), per_class)

    labels = ("Band", "2 lobes", "3 lobes", "4 lobes", "≥5 lobes")
    matrix = metrics["confusion_matrix"]
    matrix_columns = ("true_class", *labels)
    counts = [dict(zip(matrix_columns, (label, *row))) for label, row in zip(labels, matrix)]
    write_csv(output_dir / "confusion_matrix.csv", matrix_columns, counts)

    accuracy = metrics["accuracy"]
    correct = metrics["correct"]
    total = metrics["total"]
    title = f"{model_name} | Test {accuracy:.2%} ({correct}/{total})"
    plot_confusion_matrix(output_dir / "confusion_matrix.png", matrix, labels, title)


def load_checkpoint(checkpoint):
    """Load either a standalone state dictionary or a training checkpoint."""
    model, _, _ = build_model(initialize=False)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_data.get("model_state_dict", checkpoint_data), strict=True)
    return model


def evaluate_checkpoint(*, checkpoint, test_csv, data_root, output_dir, cfg, device):
    """Evaluate one fixed checkpoint and write its predictions and metrics."""
    if output_dir.exists():
        raise FileExistsError(f"Evaluation directory already exists: {output_dir}")
    use_cuda = device.type == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for CPU evaluation.")

    rows = read_manifest(test_csv, data_root)
    loader = make_loader(rows, cfg, split="test", pin_memory=use_cuda)
    print(f"Evaluating {len(rows)} Test images on {device} using {checkpoint}", flush=True)
    model = load_checkpoint(checkpoint).to(device)
    predictions, loss = infer(model, loader, rows, device, cfg["amp"] and use_cuda)
    metrics = summarize(predictions, CLASSES)

    output_dir.mkdir(parents=True, exist_ok=False)
    save_test(output_dir, predictions, metrics, "LoDiNeXt")
    write_json(output_dir / "metrics.json", {**metrics, "loss": loss})
    print(f"Test accuracy {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})", flush=True)
    print(f"Evaluation outputs: {output_dir}", flush=True)


def run(args):
    evaluate_checkpoint(
        checkpoint=args.checkpoint,
        test_csv=args.test_csv,
        data_root=args.data_root,
        output_dir=args.output_dir,
        cfg=load_config(args.config),
        device=torch.device(args.device),
    )


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True, help="LoDiNeXt checkpoint to evaluate.")
    cli.add_argument("--test-csv", type=Path, required=True, help="Test manifest with reference labels.")
    cli.add_argument("--data-root", type=Path, required=True, help="Image root for the Test manifest.")
    cli.add_argument("--config", type=Path, help="Optional configuration used to match model preprocessing.")
    cli.add_argument("--output-dir", type=Path, required=True, help="New directory for evaluation outputs.")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return cli.parse_args()


if __name__ == "__main__":
    run(parse_args())
