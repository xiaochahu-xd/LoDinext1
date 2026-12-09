"""Five-class ConvNeXtV2 classifier with spatially adaptive fusion."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from engine.files import file_digest

from .sald import SALD


MODEL = "convnextv2_base.fcmae_ft_in1k"
EXPECTED_TENSORS = "62b2f3ec9cd4a7af47c094ee6d4f37e68453730b1c3ca0849daf5ccc69e49d26297dda305066ada699fdb4a2f2284acd4ab57d1e44d7bb9c5411bed03c43cb18"


def tensor_digest(state):
    digest = hashlib.blake2b()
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
    digest = tensor_digest(state)
    if digest != EXPECTED_TENSORS:
        raise ValueError(f"Pretrained tensors differ from the expected {MODEL}: {path or 'timm'} ({digest})")
    if path:
        backbone.load_state_dict(state, strict=True)
    source = str(path) if path else f"timm:{MODEL}"
    print(f"[PRETRAINED MATCH] {source} | {len(state)} tensors", flush=True)
    return backbone, dict(source=source, tensors=len(state), tensor_digest=digest,
                          file_digest=file_digest(path) if path else None)


class LoDiNeXt(nn.Module):
    """Insert SALD at the output of the third ConvNeXtV2 stage."""

    def __init__(self, backbone, initializer):
        super().__init__()
        self.base = backbone
        self.ldme = SALD()
        self.initializer = initializer

    def forward(self, inputs):
        features = self.base.stem(inputs)
        for stage_number, stage in enumerate(self.base.stages, start=1):
            features = stage(features)
            if stage_number == 3:
                features = self.ldme(features)
        normalized = self.base.norm_pre(features)
        return self.base.forward_head(normalized)


def build_model(num_classes: int = 5, pretrained_path=None, *, initialize=True):
    """Return the classifier and its two optimizer parameter groups."""
    backbone, initializer = build_backbone(pretrained_path, initialize=initialize)
    backbone.reset_classifier(num_classes=num_classes)
    model = LoDiNeXt(backbone, initializer)
    # The newly initialized SALD block and classification head share a learning rate.
    task = list(model.ldme.parameters()) + list(model.base.head.parameters())
    task_ids = {id(param) for param in task}
    base = [param for param in model.parameters() if id(param) not in task_ids]
    return model, base, task


def forward_check():
    """Verify the five-class model with a synthetic image on CPU."""
    model, _, _ = build_model(num_classes=5, initialize=False)
    model.eval()
    image = torch.randn(1, 3, 384, 384)
    with torch.inference_mode():
        logits = model(image)

    sald_parameters = sum(parameter.numel() for parameter in model.ldme.parameters())
    backbone_parameters = sum(parameter.numel() for parameter in model.base.parameters())
    if tuple(logits.shape) != (1, 5) or not torch.isfinite(logits).all():
        raise RuntimeError("Expected five finite logits for one input image.")
    if sald_parameters != 299_179:
        raise RuntimeError(f"Unexpected SALD parameter count: {sald_parameters:,}")

    print(f"Output shape: {tuple(logits.shape)}")
    print(f"SALD parameters: {sald_parameters:,} ({sald_parameters / backbone_parameters:.2%} of backbone)")


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    forward_check()
