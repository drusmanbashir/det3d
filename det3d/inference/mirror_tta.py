"""nnDetection mirror test-time augmentation for RetinaUNet inference."""

import torch


def inference_tta(configs):  #AI
    """dataset_params inference_tta: nnDetection mirror count (8 = all 3D mirrors, 4 = the 2D ones).
    Blank, or absent in older checkpoints: 0, no TTA."""
    num_tta = configs["dataset_params"].get("inference_tta")
    num_tta = 0 if num_tta is None else int(num_tta)
    return num_tta


MIRROR_AXES_BY_TTA = {0: (), 4: (0, 1), 8: (0, 1, 2)}  # nnDetection get_tta_transforms view counts -> fran axes


def resolve_mirror_axes(dataset_params) -> tuple[int, ...]:
    """fran mirror axes from a det run's saved settings: `inference_mirror_axes`, or nnDetection's view count
    `inference_tta` (8 = all 3D flips, 4 = the 2D ones, 0/absent = none). Both saved must agree."""
    from fran.inference.helpers import mirror_axes_from_params

    tta = dataset_params.get("inference_tta")
    by_tta = None if tta is None else MIRROR_AXES_BY_TTA.get(int(tta))
    if tta is not None and by_tta is None:
        raise ValueError(f"inference_tta={tta}: supported view counts {sorted(MIRROR_AXES_BY_TTA)}")
    by_axes = None
    if dataset_params.get("inference_mirror_axes") is not None:
        by_axes = mirror_axes_from_params(dataset_params)
        if by_axes not in MIRROR_AXES_BY_TTA.values():
            raise ValueError(f"inference_mirror_axes={by_axes}: det3d supported axes {list(MIRROR_AXES_BY_TTA.values())}")
    if by_tta is not None and by_axes is not None and by_tta != by_axes:
        raise ValueError(f"inference_tta={tta} and inference_mirror_axes={by_axes} disagree")
    axes = by_axes if by_axes is not None else (by_tta or ())
    return axes


def tta_count(mirror_axes) -> int:
    """nnDetection view count of fran mirror axes (get_tta_transforms and the ensembler slots follow it)."""
    counts = {axes: n for n, axes in MIRROR_AXES_BY_TTA.items()}
    axes = tuple(mirror_axes)
    if axes not in counts:
        raise ValueError(f"det3d mirror TTA supports axes {list(counts)}, got {axes}")
    return counts[axes]


def mirror_tta_step(net, data, num_tta):  #AI
    """Run net.inference_step on every view from nnDetection's get_tta_transforms and map each
    prediction back with its inverse (seg flipped back, boxes mirrored back).

    Args:
        net: nnDetection network with inference_step(data) -> pred_boxes / pred_scores / pred_labels / pred_seg
        data: [N, C, *spatial] tile batch
        num_tta: mirror count; 0 runs the unchanged view only

    Returns:
        list[dict]: one inverted prediction per view; pred_boxes stay per view for the box merge
        Tensor: pred_seg averaged over views [N, C, *spatial]
    """
    import nndet.compat  # noqa: F401
    from nndet.inference.transforms import get_tta_transforms

    transforms, inverses = get_tta_transforms(num_tta, True)
    views = []
    for transform, inverse in zip(transforms, inverses):
        pred = net.inference_step(transform(data=data)["data"])
        views.append(inverse(**pred))
    seg = torch.stack([view["pred_seg"] for view in views]).mean(dim=0)
    return views, seg
