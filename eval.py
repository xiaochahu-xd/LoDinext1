"""Evaluate a LoDiNeXt checkpoint and export five-class predictions and metrics."""

import argparse
from pathlib import Path

import torch

from data.dataset import make_loader
from data.manifest import CLASSES, load_config, read_manifest
from engine.evaluation import infer, save_test, summarize
from engine.files import write_json
from models.lodinext import build_model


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
