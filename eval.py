"""Evaluate a LoDiNeXt checkpoint and export five-class predictions and metrics."""

import argparse
from pathlib import Path

import torch

from data.dataset import make_loader
from data.manifest import CLASSES, load_config, read_manifest
from engine.evaluation import infer, save_test, summarize
from engine.files import write_json
from models.lodinext import build_model


def run(args):
    cfg = load_config(args.config)
    device = torch.device(args.device)
    rows = read_manifest(args.test_csv, args.data_root)
    loader = make_loader(rows, cfg, split="test", pin_memory=device.type == "cuda")
    model, _, _ = build_model(initialize=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    del state
    amp = cfg["amp"] and device.type == "cuda"
    predictions, loss = infer(model.to(device), loader, rows, device, amp)
    metrics = summarize(predictions, CLASSES)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_test(args.output_dir, predictions, metrics, "LoDiNeXt")
    write_json(args.output_dir / "metrics.json", {**metrics, "loss": loss})
    print(f"Test accuracy {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--test-csv", type=Path, required=True)
    cli.add_argument("--data-root", type=Path, default=Path("."))
    cli.add_argument("--config", type=Path)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(cli.parse_args())
