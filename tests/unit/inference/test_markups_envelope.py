import json

import numpy as np
import SimpleITK as sitk

from det3d.inference.markups import roi_center_size_from_voxel_box
from det3d.run.inference.sidecar_to_mrk import as_sidecar


def image(direction):
    img = sitk.Image(20, 20, 20, sitk.sitkUInt8)
    img.SetSpacing((2.0, 3.0, 4.0))
    img.SetOrigin((10.0, 20.0, 30.0))
    img.SetDirection(direction)
    return img


def test_float_box_keeps_subvoxel_extent():
    box = [1.5, 2.0, 3.0, 4.5, 6.0, 9.0]
    center, size = roi_center_size_from_voxel_box(image((1, 0, 0, 0, 1, 0, 0, 0, 1)), box)
    lo, hi = np.array(box[:3]), np.array(box[3:])
    spacing, origin = np.array([2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0])
    assert np.allclose(center, origin + spacing * ((lo + hi) / 2 - 0.5))
    assert np.allclose(size, spacing * (hi - lo))


def test_flipped_direction_gives_positive_size():
    box = [0, 0, 0, 4, 4, 4]
    _, size = roi_center_size_from_voxel_box(image((-1, 0, 0, 0, -1, 0, 0, 0, 1)), box)
    assert np.allclose(size, [8.0, 12.0, 16.0])


def test_box_list_sidecar_maps_to_case_image(tmp_path):
    (tmp_path / "img").mkdir()
    sitk.WriteImage(image((1, 0, 0, 0, 1, 0, 0, 0, 1)), str(tmp_path / "img/case_1.nii.gz"))
    fn = tmp_path / "case_1.json"
    fn.write_text(json.dumps([{"bbox_xyzxyz": [1, 2, 3, 4, 5, 6], "label": 2, "score": 0.7}]))
    sidecar = as_sidecar(fn, tmp_path / "img")
    assert sidecar["case_id"] == "case_1" and sidecar["predictions"][0]["bbox_voxel_full"] == [1, 2, 3, 4, 5, 6]
    (tmp_path / "settings.json").write_text(json.dumps({"x": 1}))
    assert as_sidecar(tmp_path / "settings.json", tmp_path / "img") is None


def test_view_sidecar_finds_its_case_image(tmp_path):
    (tmp_path / "img").mkdir()
    sitk.WriteImage(image((1, 0, 0, 0, 1, 0, 0, 0, 1)), str(tmp_path / "img/test_000001_x.nii.gz"))
    fn = tmp_path / "test_000001_x_flip_y.json"
    fn.write_text(json.dumps([{"bbox_xyzxyz": [1, 2, 3, 4, 5, 6], "label": 2, "score": 0.7}]))
    assert as_sidecar(fn, tmp_path / "img")["source_image"].endswith("test_000001_x.nii.gz")
