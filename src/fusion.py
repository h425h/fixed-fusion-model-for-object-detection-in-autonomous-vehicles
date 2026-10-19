import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

from models import build_detector


class FixedFusionDetector(nn.Module):
    """
    Neck-level RGB/event fusion, parameterized by model_name so any
    supported YOLO family/size (default yolo11s) can be used.

    Verified against the actual yolo26.yaml layer graph
    (identical backbone/neck/head layout to yolo11.yaml).
    """

    def __init__(self, weights, num_classes, device, model_name="yolo11s"):
        super().__init__()

        rgb = build_detector("rgb", weights, num_classes, device, model_name=model_name)
        event = build_detector(
            "event", weights, num_classes, device, model_name=model_name
        )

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

        # DetectionModel.init_criterion picks E2ELoss
        # vs v8DetectionLoss based on this attribute
        self.end2end = getattr(self.detect, "end2end", False)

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

    def _forward(self, rgbImage, eventImage, alpha=None):
        rgbP3, rgbP4, rgbP5 = self._forwardBackboneNeck(self.rgbBackboneNeck, rgbImage)

        eventP3, eventP4, eventP5 = self._forwardBackboneNeck(
            self.eventBackboneNeck, eventImage
        )

        # alpha=None keeps the fixed even blend. A per-sample alpha arrives as
        # (B,) and is reshaped to broadcast over channels and space.
        if alpha is None:
            rgbWeight = 0.5
        else:
            rgbWeight = torch.as_tensor(
                alpha, dtype=rgbP3.dtype, device=rgbP3.device
            ).reshape(-1, 1, 1, 1)
        eventWeight = 1.0 - rgbWeight

        fusedP3 = rgbWeight * rgbP3 + eventWeight * eventP3
        fusedP4 = rgbWeight * rgbP4 + eventWeight * eventP4
        fusedP5 = rgbWeight * rgbP5 + eventWeight * eventP5

        return self.detect([fusedP3, fusedP4, fusedP5])

    def forward(self, x, *args, **kwargs):
        """
        Training:
            x is a dict containing imgRgb, imgEvent and labels, and optionally
            alpha to weight the blend per sample.

        Inference:
            x is a tuple/list (rgbImage, eventImage) or (rgbImage, eventImage, alpha).
        """
        if isinstance(x, dict):
            if "imgRgb" not in x or "imgEvent" not in x:
                raise KeyError("Fusion batch requires 'imgRgb' and 'imgEvent'.")

            preds = self._forward(x["imgRgb"], x["imgEvent"], x.get("alpha"))

            if self.criterion is None:
                self.criterion = DetectionModel.init_criterion(self)

            return self.criterion(preds, x)

        if isinstance(x, (tuple, list)) and len(x) in (2, 3):
            return self._forward(*x)

        raise TypeError(
            "Fusion model expects a training dict, (rgbImage, eventImage), "
            "or (rgbImage, eventImage, alpha)."
        )

class LearnedFusionDetector(FixedFusionDetector):
    """Fusion detector with an MLP that learns the RGB blend weight."""

    def __init__(self, weights, num_classes, device, model_name="yolo11s"):
        super().__init__(weights, num_classes, device, model_name)

        self.gate = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def _forward(self, rgbImage, eventImage, indicators=None):
        if indicators is None:
            raise ValueError("Learned gate requires five quality indicators.")

        rgbP3, rgbP4, rgbP5 = self._forwardBackboneNeck(
            self.rgbBackboneNeck, rgbImage
        )
        eventP3, eventP4, eventP5 = self._forwardBackboneNeck(
            self.eventBackboneNeck, eventImage
        )

        indicators = indicators.to(
            device=rgbP3.device, dtype=rgbP3.dtype
        )
        rgbWeight = self.gate(indicators).reshape(-1, 1, 1, 1)
        eventWeight = 1.0 - rgbWeight

        fusedP3 = rgbWeight * rgbP3 + eventWeight * eventP3
        fusedP4 = rgbWeight * rgbP4 + eventWeight * eventP4
        fusedP5 = rgbWeight * rgbP5 + eventWeight * eventP5

        return self.detect([fusedP3, fusedP4, fusedP5])

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            required = ("imgRgb", "imgEvent", "indicators")
            if any(key not in x for key in required):
                raise KeyError(
                    "Learned fusion batch requires imgRgb, imgEvent, and indicators."
                )

            preds = self._forward(
                x["imgRgb"], x["imgEvent"], x["indicators"]
            )

            if self.criterion is None:
                self.criterion = DetectionModel.init_criterion(self)

            return self.criterion(preds, x)

        if isinstance(x, (tuple, list)) and len(x) == 3:
            return self._forward(*x)

        raise TypeError(
            "Learned fusion expects a training dict or "
            "(rgbImage, eventImage, indicators)."
        )
