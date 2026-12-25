import torch

from det3d.inference.post import SaveDetOutputd


def test_free_ensemble_uses_nndet_box_convention_for_iou():
    meta = {"spatial_shape": (10, 10, 10)}
    first = torch.tensor([[2., 2., 2., 5., 5., 5.]])
    second = torch.tensor([[3., 2., 2., 6., 5., 5.]])
    members = []
    for box in (first, second):
        members.append({"pred_box": box, "pred_score": torch.tensor([1.]),
                        "pred_label": torch.tensor([1]), "full_meta": meta})

    result = SaveDetOutputd.fuse("image.nii.gz", members)

    expected = torch.tensor([[2.375, 2., 2., 5.375, 5., 5.]])
    torch.testing.assert_close(result["pred_box"], expected)
