"""Five-class ConvNeXtV2 classifier with spatially adaptive fusion."""

from torch import nn

from .backbone import build_backbone
from .sald import SALD


class LoDiNeXt(nn.Module):
    def __init__(self, backbone, initializer):
        super().__init__()
        self.base = backbone
        self.ldme = SALD()
        self.initializer = initializer

    def forward(self, inputs):
        features = self.base.stem(inputs)
        for index, stage in enumerate(self.base.stages):
            features = stage(features)
            if index == 2:
                features = self.ldme(features)
        return self.base.forward_head(self.base.norm_pre(features))


def build_model(num_classes: int = 5, pretrained_path=None, *, initialize=True):
    backbone, initializer = build_backbone(pretrained_path, initialize=initialize)
    backbone.reset_classifier(num_classes=num_classes)
    model = LoDiNeXt(backbone, initializer)
    task = list(model.ldme.parameters()) + list(model.base.head.parameters())
    task_ids = {id(param) for param in task}
    base = [param for param in model.parameters() if id(param) not in task_ids]
    return model, base, task
