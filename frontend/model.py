from pathlib import Path
import threading
import shutil
from tempfile import TemporaryFile

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

MODELS = ("tu-convnext_tiny", "tu-convnextv2_tiny")
SIZE = (128, 800)
SETTINGS = ((.50, .10, 150, .20), (.75, .10, 150, .10),
            (.25, .20, 40, .10), (.75, .20, 500, .10))
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
COLORS = ("#E16646", "#D5A333", "#28B5AC", "#796CE5")
WEIGHTS = Path(__file__).resolve().with_name("surfaceguard-ensemble.pth")


def load_weights():
    if WEIGHTS.is_file():
        return torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    with TemporaryFile() as bundle:
        for index in range(4):
            path = WEIGHTS.parent / "weights" / f"ensemble.{index:02d}"
            with path.open("rb") as part:
                shutil.copyfileobj(part, bundle)
        bundle.seek(0)
        return torch.load(bundle, map_location="cpu", weights_only=True)


class Inspector:
    def __init__(self):
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        self.lock = threading.Lock()
        self.models = []
        weights = load_weights()
        for name in MODELS:
            model = smp.Unet(name, encoder_weights=None, classes=4,
                             decoder_attention_type="scse",
                             aux_params={"classes": 4, "dropout": 0.2})
            model.load_state_dict(weights.pop(name))
            self.models.append(model.eval().to(memory_format=torch.channels_last))

    @torch.inference_mode()
    def predict(self, image, bounds=None):
        x = (torch.from_numpy(image).float() / 255 - .449) / .226
        x = x[None, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        outputs = []
        with self.lock:
            for model in self.models:
                original, presence = model(x)
                reverse, reverse_presence = model(x.flip(-1))
                masks = (original.sigmoid() + reverse.sigmoid().flip(-1)) / 2
                gates = (presence.sigmoid() + reverse_presence.sigmoid()) / 2
                outputs.append((masks[0].half().float().numpy(), gates[0].numpy()))
        (a, pa), (b, pb) = outputs
        left, top, right, bottom = bounds or (0, 0, SIZE[1], SIZE[0])
        result = []
        for c, (weight, cutoff, floor, gate) in enumerate(SETTINGS):
            if (1 - weight) * pa[c] + weight * pb[c] > gate:
                mask = (1 - weight) * a[c] + weight * b[c] > cutoff
                valid = np.zeros(SIZE, dtype=np.uint8)
                valid[top:bottom, left:right] = clean_mask(mask[top:bottom, left:right], floor, 3 if c < 2 else 0)
                result.append(valid)
            else:
                result.append(np.zeros(SIZE, dtype=np.uint8))
        return result


def clean_mask(mask, min_area, close):
    mask = mask.astype(np.uint8)
    if not mask.any():
        return mask
    if close:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False  # Background
    return keep[labels].astype(np.uint8)


def rle_encode(mask):
    pixels = np.pad(mask.ravel(order="F"), 1)
    # Run boundaries
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))
