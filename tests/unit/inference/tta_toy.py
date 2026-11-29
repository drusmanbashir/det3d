"""Toy RetinaUNet stand-in for mirror TTA parity tests: position-sensitive seg, several boxes with tied scores."""
import torch

SHAPE = (24, 28, 20)
OBJECTS = ((slice(8, 14), slice(10, 19), slice(5, 9)), (slice(2, 6), slice(3, 8), slice(12, 17)))


class ToyTieNet(torch.nn.Module):  #AI
    """Boxes of every nonzero block plus a shifted copy; scores quantised to 0.5 so views tie. Boxes nnDetection
    xyxyzz, tile-local; seg = the input itself plus a ramp, so a missed flip changes it."""

    topk_candidates = 1000
    detections_per_img = 25
    remove_small_boxes = 0.0

    def inference_step(self, data, **_):
        boxes, scores = [], []
        vol = data[0, 0]
        for level, score in ((0.75, 0.5), (0.25, 0.5)):
            mask = (vol > level - 0.2) & (vol < level + 0.2)
            if not mask.any():
                continue
            idx = mask.nonzero().float()
            lo, hi = idx.min(0).values, idx.max(0).values
            box = torch.stack([lo[0], lo[1], hi[0], hi[1], lo[2], hi[2]])
            boxes += [box, box + torch.tensor([1.0, 0, 1, 0, 0, 0])]
            scores += [score, score]
        ramp = torch.linspace(0, 1, data.shape[2]).view(1, 1, -1, 1, 1)
        return {
            "pred_boxes": [torch.stack(boxes)],
            "pred_scores": [torch.tensor(scores)],
            "pred_labels": [torch.zeros(len(scores))],
            "pred_seg": torch.cat([data, data * ramp], dim=1),
        }


def volume():  #AI
    vol = torch.zeros(1, 1, *SHAPE)
    vol[(0, 0) + OBJECTS[0]] = 0.75
    vol[(0, 0) + OBJECTS[1]] = 0.25
    return vol
