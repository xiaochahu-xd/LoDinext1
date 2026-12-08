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
from models.lodinext import build_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run(args):
    cfg = load_config(args.config)
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Run already exists: {out}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the formal FP16 AMP run")
    amp = cfg["amp"] and device.type == "cuda"
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_all(cfg["seed"])
    train_rows = read_manifest(args.train_csv, args.data_root)
    val_rows = read_manifest(args.val_csv, args.data_root)
    train_loader = make_loader(train_rows, cfg, split="train", pin_memory=device.type == "cuda")
    val_loader = make_loader(val_rows, cfg, split="val", pin_memory=device.type == "cuda")
    model, backbone, new = build_model(pretrained_path=args.pretrained_path)
    out.mkdir(parents=True, exist_ok=False)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": cfg["backbone_lr"]},
                                   {"params": new, "lr": cfg["module_head_lr"]}],
                                  weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=cfg["amp_init_scale"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    candidates = {"raw": model, "ema": ema}
    best = {variant: (-1.0, 0) for variant in candidates}
    for epoch in range(1, cfg["max_epochs"] + 1):
        train_epoch(model, ema, train_loader, optimizer, scaler, criterion, cfg, device, epoch)
        for variant in candidates:
            val_pred, _ = infer(candidates[variant], val_loader, val_rows, device, amp)
            metrics = summarize(val_pred, CLASSES)
            acc, macro_f1 = metrics["accuracy"], metrics["macro_f1"]
            print(f"epoch={epoch} {variant.upper()} Val accuracy={acc:.4%} Macro-F1={macro_f1:.4%}",
                  flush=True)
            if acc > best[variant][0]:
                best[variant] = (acc, epoch)
                pending = out / f"best_{variant}.pending.pth"
                torch.save({"model_state_dict": candidates[variant].state_dict(), "epoch": epoch, "arch": "lodinext",
                            "variant": variant, "val_accuracy": acc}, pending)
                pending.replace(out / f"best_{variant}.pth")
        if epoch - max(best_epoch for _, best_epoch in best.values()) >= cfg["patience"]:
            print(f"Early stop at epoch {epoch}", flush=True)
            break

    selected = max(("ema", "raw"), key=lambda variant: best[variant][0])
    best_acc, best_epoch = best[selected]
    checkpoint = out / f"best_{selected}.pth"
    print(f"Selected {selected.upper()} at epoch {best_epoch}, validation accuracy {best_acc:.2%}")
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train-csv", type=Path, required=True)
    cli.add_argument("--val-csv", type=Path, required=True)
    cli.add_argument("--data-root", type=Path, default=Path("."))
    cli.add_argument("--config", type=Path)
    cli.add_argument("--pretrained-path", type=Path, help="Local ImageNet backbone weights.")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(cli.parse_args())
