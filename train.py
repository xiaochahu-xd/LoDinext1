"""Train LoDiNeXt and select a checkpoint by validation accuracy."""

import argparse
import copy
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from data.dataset import make_loader
from data.manifest import CLASSES, load_config, read_manifest
from engine.evaluation import infer, summarize
from engine.training import train_epoch
from eval import evaluate_checkpoint
from models.lodinext import build_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_checkpoint(output_dir, model, variant, epoch, accuracy):
    """Replace the best checkpoint only after its new contents have been saved."""
    checkpoint = output_dir / f"best_{variant}.pth"
    pending = checkpoint.with_suffix(".pending.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "arch": "lodinext",
            "variant": variant,
            "val_accuracy": accuracy,
        },
        pending,
    )
    pending.replace(checkpoint)


def fit(args, cfg, device, train_rows, val_rows):
    """Train RAW and EMA candidates and select the best validation checkpoint."""
    use_cuda = device.type == "cuda"
    use_amp = cfg["amp"] and use_cuda
    train_loader = make_loader(train_rows, cfg, split="train", pin_memory=use_cuda)
    val_loader = make_loader(val_rows, cfg, split="val", pin_memory=use_cuda)

    print("Building LoDiNeXt and initializing the backbone.", flush=True)
    model, backbone_parameters, task_parameters = build_model(pretrained_path=args.pretrained_path)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    # Use separate learning rates for the pretrained backbone and new layers.
    parameter_groups = [
        {"params": backbone_parameters, "lr": cfg["backbone_lr"]},
        {"params": task_parameters, "lr": cfg["module_head_lr"]},
    ]
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp, init_scale=cfg["amp_init_scale"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    candidates = {"raw": model, "ema": ema}
    best = {variant: (-1.0, 0) for variant in candidates}
    print(
        f"Monitoring validation accuracy from epoch 1 for RAW and EMA "
        f"(decay={cfg['ema_decay']}, patience={cfg['patience']}).",
        flush=True,
    )
    for epoch in range(1, cfg["max_epochs"] + 1):
        train_loss, skipped = train_epoch(
            model, ema, train_loader, optimizer, scaler, criterion, cfg, device, epoch
        )
        print(f"epoch={epoch} Train loss={train_loss:.4f} skipped_batches={skipped}", flush=True)
        for variant, candidate in candidates.items():
            predictions, val_loss = infer(candidate, val_loader, val_rows, device, use_amp)
            metrics = summarize(predictions, CLASSES)
            accuracy = metrics["accuracy"]
            print(
                f"epoch={epoch} {variant.upper()} Val loss={val_loss:.4f} "
                f"accuracy={accuracy:.4%} Macro-F1={metrics['macro_f1']:.4%}",
                flush=True,
            )
            if accuracy > best[variant][0]:
                save_checkpoint(args.output_dir, candidate, variant, epoch, accuracy)
                best[variant] = (accuracy, epoch)

        # Give both candidates the full patience window after either improves.
        last_improvement = max(best_epoch for _, best_epoch in best.values())
        if epoch - last_improvement >= cfg["patience"]:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    # Prefer EMA when both variants reach the same best validation accuracy.
    selected = max(("ema", "raw"), key=lambda variant: best[variant][0])
    best_acc, best_epoch = best[selected]
    checkpoint = args.output_dir / f"best_{selected}.pth"
    print(f"Selected {selected.upper()} at epoch {best_epoch}, validation accuracy {best_acc:.2%}", flush=True)
    print(f"Checkpoint: {checkpoint}", flush=True)
    return checkpoint


def run(args):
    cfg = load_config(args.config)
    if cfg.get("monitor", "val_acc") != "val_acc":
        raise ValueError("The LoDiNeXt training protocol requires monitor=val_acc.")
    if args.output_dir.exists():
        raise FileExistsError(f"Run already exists: {args.output_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for CPU training.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(cfg["seed"])

    print("Loading training and validation manifests.", flush=True)
    train_rows = read_manifest(args.train_csv, args.data_root)
    val_rows = read_manifest(args.val_csv, args.data_root)
    print(f"Train images={len(train_rows)} Val images={len(val_rows)} device={device}", flush=True)
    checkpoint = fit(args, cfg, device, train_rows, val_rows)

    if args.test_csv is not None:
        print("Evaluating the selected checkpoint on Test.", flush=True)
        evaluate_checkpoint(
            checkpoint=checkpoint,
            test_csv=args.test_csv,
            data_root=args.data_root,
            output_dir=args.output_dir / "evaluation",
            cfg=cfg,
            device=device,
        )


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train-csv", type=Path, required=True, help="Training manifest.")
    cli.add_argument("--val-csv", type=Path, required=True, help="Validation manifest used for checkpoint selection.")
    cli.add_argument("--test-csv", type=Path, help="Optional manifest evaluated after checkpoint selection.")
    cli.add_argument("--data-root", type=Path, required=True, help="Image root shared by all supplied manifests.")
    cli.add_argument("--config", type=Path, help="Optional training and preprocessing configuration.")
    cli.add_argument("--pretrained-path", type=Path, help="Local ImageNet backbone weights.")
    cli.add_argument("--output-dir", type=Path, required=True, help="New directory for checkpoints and optional evaluation.")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return cli.parse_args()


if __name__ == "__main__":
    run(parse_args())
