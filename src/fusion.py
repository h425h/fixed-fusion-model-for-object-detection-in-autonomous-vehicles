import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

from models import build_detector


class FixedFusionDetector(nn.Module):
    """
    YOLO11s neck-level RGB/event fusion.

    Each modality has its own YOLO11s backbone + neck.
    Corresponding P3/P4/P5 features are fused with fixed 0.5/0.5
    averaging and passed through a shared YOLO Detect head.
    """

    def __init__(self, weights, num_classes, device):
        super().__init__()

        rgb = build_detector("rgb", weights, num_classes, device)
        event = build_detector("event", weights, num_classes, device)

        # Keep backbone + neck from each modality.
        self.rgbBackboneNeck = nn.ModuleList(rgb.model[:23])
        self.eventBackboneNeck = nn.ModuleList(event.model[:23])

        # Shared detection head, initialized from the RGB pretrained model.
        self.detect = rgb.model[23]
        self.model = nn.ModuleList([self.detect])

        # Reuse the normal YOLO detection loss.
        self.criterion = None
        self.nc = num_classes
        self.args = rgb.args
        self.device = device

    @staticmethod
    def _forwardBackboneNeck(layers, x):
        """Run YOLO layers 0-22 and return P3/P4/P5."""
        y = []

        for layer in layers:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    x = y[layer.f]
                else:
                    x = [x if j == -1 else y[j] for j in layer.f]

            x = layer(x)
            y.append(x if layer.i in range(23) else None)

        return y[16], y[19], y[22]

    def _forward(self, rgbImage, eventImage):
        rgbP3, rgbP4, rgbP5 = self._forwardBackboneNeck(
            self.rgbBackboneNeck, rgbImage
        )

        eventP3, eventP4, eventP5 = self._forwardBackboneNeck(
            self.eventBackboneNeck, eventImage
        )

        fusedP3 = 0.5 * rgbP3 + 0.5 * eventP3
        fusedP4 = 0.5 * rgbP4 + 0.5 * eventP4
        fusedP5 = 0.5 * rgbP5 + 0.5 * eventP5

        return self.detect([fusedP3, fusedP4, fusedP5])

    def forward(self, x, *args, **kwargs):
        """
        Training:
            x is a dict containing imgRgb, imgEvent and labels.

        Inference:
            x is a tuple/list (rgbImage, eventImage).
        """
        if isinstance(x, dict):
            if "imgRgb" not in x or "imgEvent" not in x:
                raise KeyError("Fusion batch requires 'imgRgb' and 'imgEvent'.")

            preds = self._forward(x["imgRgb"], x["imgEvent"])

            if self.criterion is None:
                self.criterion = DetectionModel.init_criterion(self)

            return self.criterion(preds, x)

        if isinstance(x, (tuple, list)) and len(x) == 2:
            return self._forward(x[0], x[1])

        raise TypeError(
            "Fusion model expects a training dict or (rgbImage, eventImage)."
        )
