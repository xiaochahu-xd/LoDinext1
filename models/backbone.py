"""Load and verify the exact FCMAE ImageNet-1K ConvNeXtV2-Base tensors."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import torch

from engine.files import sha


MODEL = "convnextv2_base.fcmae_ft_in1k"
OFFICIAL_TENSORS_SHA256 = "eb50c579d416c59c40e94173416c84599ef467aa28027485eb871f5ee76440cd"


def tensor_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        descriptor = (name, str(value.dtype), list(value.shape))
        digest.update(json.dumps(descriptor, separators=(",", ":")).encode() + b"\n")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def offline_state(path):
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, Mapping):
        loaded = next((loaded[key] for key in ("state_dict", "model_state_dict", "model")
                       if isinstance(loaded.get(key), Mapping)), loaded)
    if not isinstance(loaded, Mapping) or not loaded or not all(torch.is_tensor(v) for v in loaded.values()):
        raise ValueError(f"Expected a PyTorch state dict: {path}")
    if all(name.startswith("module.") for name in loaded):
        return {name[7:]: value for name, value in loaded.items()}
    return loaded


def build_backbone(pretrained_path=None, *, initialize=True):
    import timm

    backbone = timm.create_model(MODEL, pretrained=initialize and pretrained_path is None, num_classes=1000)
    if not initialize:
        return backbone, None
    path = Path(pretrained_path).resolve(strict=True) if pretrained_path is not None else None
    state = offline_state(path) if path else backbone.state_dict()
    digest = tensor_sha(state)
    if digest != OFFICIAL_TENSORS_SHA256:
        raise ValueError(f"Pretrained tensor SHA-256 differs from the verified {MODEL}: {path or 'timm'} ({digest})")
    if path:
        backbone.load_state_dict(state, strict=True)
    source = str(path) if path else f"timm:{MODEL}"
    print(f"[PRETRAINED MATCH] {source} | {len(state)} tensors | SHA-256 {digest}", flush=True)
    return backbone, dict(source=source, tensors=len(state), tensor_sha256=digest,
                          file_sha256=sha(path) if path else None)
