"""Run one optimizer epoch and update EMA on successful parameter updates."""

import torch
from torch import nn


@torch.no_grad()
def update_ema(ema, model, decay):
    """Average trainable parameters and copy the current model buffers."""
    for average, current in zip(ema.parameters(), model.parameters()):
        average.mul_(decay).add_(current, alpha=1 - decay)
    for average, current in zip(ema.buffers(), model.buffers()):
        average.copy_(current)


def train_epoch(model, ema, batches, optimizer, scaler, criterion, cfg, device, epoch):
    """Return mean loss over successful updates and the skipped batch count."""
    model.train()
    loss_sum = 0.0
    steps = 0
    skipped = 0

    for index, (images, targets, _) in enumerate(batches, 1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            loss = criterion(model(images), targets)
        if not torch.isfinite(loss):
            skipped += 1
            continue

        # Clip the original gradients after undoing mixed-precision scaling.
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
        if not torch.isfinite(gradient_norm):
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update(new_scale=max(1., scaler.get_scale() / 2.))
            skipped += 1
            continue
        # A falling scale indicates the optimizer skipped this update.
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            update_ema(ema, model, cfg["ema_decay"])
            steps += 1
            loss_sum += loss.item()
        else:
            skipped += 1
        if index % 25 == 0 or index == len(batches):
            print(f"epoch={epoch} batch={index}/{len(batches)} loss={loss.item():.4f} skip={skipped}", flush=True)
    if not steps:
        raise RuntimeError(f"No successful optimizer updates in epoch {epoch}")
    return loss_sum / steps, skipped
