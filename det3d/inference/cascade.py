import json
from functools import cached_property
from copy import deepcopy
from pathlib import Path
from det3d.inference.markups import markup_paths
from det3d.inference.patch import RetinaNetInferer, RetinaUNetInferer, RetinaUNetNNDetInferer
from det3d.inference.post import BoxRd, Offd, SaveDetOutputd, det_output_paths
from fran.inference import helpers
from fran.inference.cascade import CascadeInferer as FranCascadeInferer
from fran.trainers import pinned_checkpoint
from fran.transforms.inferencetransforms import SqueezeListofListsd
from monai.data.meta_tensor import MetaTensor
from utilz.imageviewers import ImageMaskBboxViewer
from utilz.listify import listify


def _finalize_postproc_keys(postproc, postproc_safe, *, safe_mode, keep_organ, save):
    """Mode's key chain; organ K on the packed seg map just before F (boxes-only chains have no F, so no K)."""
    chain = postproc_safe if safe_mode else postproc
    if keep_organ:
        parts = chain.split(",")
        if "F" in parts:
            parts.insert(parts.index("F"), "K")
            chain = ",".join(parts)
    if not save:
        chain = ",".join(k for k in chain.split(",") if k != "Sav")
    return chain


def decollate_image(img, batch_image):
    if img.dim() == 5:
        img = img[0]
    img = img.detach().cpu()
    if isinstance(img, MetaTensor):
        return img
    if isinstance(batch_image, MetaTensor):
        return MetaTensor(img, meta=deepcopy(batch_image.meta))
    return img


class DetBBoxCascadeInferer(FranCascadeInferer):
    """Localiser bbox → det patch → full-volume boxes (RetinaNet)."""

    PatchInfererCls = RetinaNetInferer
    build_kwargs = ("run_w", "run_p", "localiser_labels", "output", "save_localiser", "safe_mode", "devices", "save",
                    "project_title")
    keys_postproc = "SqL,Off,BoxR,Sav"
    keys_postproc_safe = keys_postproc  # boxes only: safe mode changes nothing

    write_seg = False

    @classmethod
    def detector_cls(cls, configs):
        return cls.PatchInfererCls

    @classmethod
    def settings_lines(cls, stage, configs, ckpt, digest):
        detector = cls.detector_cls(configs)
        settings = detector.settings_lines(stage, configs, ckpt, digest, mode="cascade")
        return settings

    @cached_property
    def output_writer(self):
        views = self.P.view_names()
        writer = SaveDetOutputd(
            output_dir=self.output_folder, run_w=self.run_w, run_p=self.run_p,
            write_seg=self.write_seg, view_names=views,
        )
        return writer

    def markup_paths(self, image):
        """The two merged markup files written for this input image."""
        _, _, roi_path = det_output_paths(self.output_folder, image)
        return markup_paths(roi_path)

    def segmentation_names(self):
        return ()

    def final_path(self, image) -> Path:
        """Boxes only: the detection sidecar `<output>/<proj_title>/<case>.json`."""
        path = Path(det_output_paths(self.output_folder, image)[1])
        return path

    def maybe_filter_images(self, imgs, overwrite=False):
        """Image files still to predict: all with overwrite, else those without their final file."""
        imgs = [Path(img) for img in listify(imgs)]
        if overwrite == False:
            imgs = [img for img in imgs if not self.final_path(img).exists()]
        return imgs

    def setup_patch_inferer(self):
        ckpt = pinned_checkpoint(self.run_p)
        output = helpers.stage_folder(self.output, self.run_p)
        detector = self.PatchInfererCls(
            run_name=self.run_p,
            ckpt=ckpt,
            output=output,
            project_title=self.project_title,
            devices=self.devices,
            patch_overlap=self.patch_overlap,
            bs=self.bs,
            safe_mode=self.safe_mode,
            params=self.params,
            debug=self.debug,
            save=False,
            mirror_axes=self.mirror_axes,
            save_views=self.save_views,
        )
        return detector

    def decollate_case(self, batch):
        return {"image": decollate_image(batch["image"], batch["image"])}

    def decollate_patches(self, pa, bboxes, full_metas):
        output = []
        for case_idx, batch in enumerate(pa[self.P.run_name]):
            item = {
                **self.decollate_case(batch),
                "pred_box": batch["pred_box"].detach().cpu(),
                "pred_label": batch["pred_label"].detach().cpu(),
                "pred_score": batch["pred_score"].detach().cpu(),
                "bounding_box": bboxes[case_idx],
                "source_image": full_metas[case_idx]["filename_or_obj"],
                "full_meta": full_metas[case_idx],
                **{key: batch[key].detach().cpu() for key in self.P.box_keys()[1:]},
                **{key.replace("box", k): batch[key.replace("box", k)].detach().cpu()
                   for key in self.P.box_keys()[1:] for k in ("label", "score")},
            }
            output.append(item)
        return output

    def create_postprocess_transforms(self):
        self.postprocess_transforms_dict = {}
        self.add_box_transforms()

    def add_box_transforms(self):
        self.postprocess_transforms_dict.update({
            "SqL": SqueezeListofListsd(keys=["bounding_box"]),
            "Off": Offd(box_keys=self.P.box_keys()),
            "BoxR": BoxRd(box_key=self.P.box_keys()),
            "Sav": self.output_writer,
        })

    def set_postprocess_tfms_keys(self):
        self.postprocess_tfms_keys = _finalize_postproc_keys(
            self.keys_postproc,
            self.keys_postproc_safe,
            safe_mode=self.safe_mode,
            keep_organ=self.organ_keep is not None,
            save=self.save,
        ) + self.views_save_key()


class DetSegBBoxCascadeInferer(DetBBoxCascadeInferer):
    """Localiser bbox → RetinaUNet patch → full-volume seg + boxes."""

    PatchInfererCls = RetinaUNetInferer
    keys_postproc = "SqL,MR,Int,W,F,R,Off,BoxR,Sav"
    keys_postproc_safe = "SqL,MR,W,F,R,Off,BoxR,Sav"
    write_seg = True

    def __init__(self, *args, use_nn_inference=None, **kwargs):
        self.use_nn_inference = use_nn_inference
        super().__init__(*args, **kwargs)

    @classmethod
    def detector_cls(cls, configs, override=None):
        if override is None:
            override = configs["plan_train"].get("use_nn_inference", True)
        detector = RetinaUNetNNDetInferer if override else cls.PatchInfererCls
        return detector

    def setup_patch_inferer(self):
        self.PatchInfererCls = self.detector_cls(self.params["configs"], self.use_nn_inference)
        self.use_nn_inference = self.PatchInfererCls is RetinaUNetNNDetInferer
        detector = super().setup_patch_inferer()
        return detector

    def fit_merge_plan(self, chunksize=12, case_ids=None):
        record = self.P.fit_merge_plan(crops=self.validation_crops, case_ids=case_ids, chunksize=chunksize)
        return record

    def validation_crops(self, images):
        data = self.load_images(images)
        try:
            bboxes = self.extract_fg_bboxes(data, overwrite=False)
        finally:
            self.release_model(self.W)
        crops = self.apply_bboxes(data, bboxes)
        return crops

    def segmentation_names(self):
        name = self.params["configs"]["model_params"].get("class_name")
        return (name,)

    def final_path(self, image) -> Path:
        return helpers.final_prediction_path(self.output_folder, image)

    def decollate_case(self, batch):
        case = {self.run_p: helpers.channel_first(batch["pred"].detach().cpu())}
        if helpers.TTA_VIEWS_KEY in batch:
            case[helpers.TTA_VIEWS_KEY] = helpers.channel_first(batch[helpers.TTA_VIEWS_KEY].detach().cpu())
        return case

    def create_postprocess_transforms(self):
        FranCascadeInferer.create_postprocess_transforms(self)
        self.add_box_transforms()


if __name__ == "__main__":
#SECTION:-------------------- --------------------------------------------------------------------------------------
# %%
    from pprint import pprint

    import SimpleITK as sitk
    import torch

    from det3d.inference.visualize import sidecar_pred_boxes
    from det3d.utils.bbox_sidecar import SidecarBoxFilter

    ct = Path("/s/xnat_shadow/misc/images/misc_00001a.nii.gz")

# %%
    localiser = helpers.resolve_localiser("lung", "NVSEG-CT")
    En = DetSegBBoxCascadeInferer(
        run_w=localiser.run, localiser_labels=localiser.labels, run_p="LIDC-PANGS",
        project_title="lidc", devices=[0], safe_mode=True, patch_overlap=0.5,
        mirror_axes=(), use_nn_inference=True, save=True,
    )
    preds = En.run([ct], chunksize=1, overwrite=True, localiser_overwrite=False)
    patch = En.P
    tile_settings = patch.model_manager.inference_tile_settings() | patch.tile_overrides

# %%
    tile_defaults = patch.model_manager.inference_tile_settings()
    tile_overrides = patch.tile_overrides
    tile_settings = tile_defaults.copy()
    tile_settings.update(tile_overrides)

# %%


    plan_path = patch.winners_path()
    plan = patch.read_merge_plan()
    print(plan_path)
    pprint(plan["parameters"])

# %%
    seg_path, = En.run([ct], chunksize=1, overwrite=True, localiser_overwrite=True)
    sidecar_path = Path(det_output_paths(En.output_folder, ct)[1])
    merged = json.loads(sidecar_path.read_text())
    score_min = En.postprocess_transforms_dict["Sav"].score_min
    visible = SidecarBoxFilter(score_min=score_min).filter_file(sidecar_path)
    print(f"{len(merged['predictions'])} merged boxes in {sidecar_path}")
    print(f"{len(visible['predictions'])} boxes at score >= {score_min}")
    print(f"Segmentation: {seg_path}")

# %%
    def viewer_volume(path):
        xyz = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).transpose(2, 1, 0)
        return torch.from_numpy(xyz)

    boxes = torch.from_numpy(sidecar_pred_boxes(visible))
    ImageMaskBboxViewer(viewer_volume(ct), viewer_volume(seg_path), boxes)

