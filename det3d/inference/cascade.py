import json
import shutil
from copy import deepcopy
from pathlib import Path
from det3d.inference.markups import markup_paths
from det3d.inference.merge_plan import DUSTING_THRESHOLD_MM
from det3d.inference.patch import RetinaNetInferer, RetinaUNetInferer, RetinaUNetNNDetInferer
from det3d.inference.post import BoxRd, Offd, SaveDetOutputd, det_output_paths
from fran.inference import helpers
from fran.inference.cascade import CascadeInferer as FranCascadeInferer
from fran.trainers import pinned_checkpoint
from fran.transforms.inferencetransforms import SqueezeListofListsd
from monai.data.meta_tensor import MetaTensor
from utilz.helpers import chunks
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

    @classmethod
    def settings_lines(cls, stage, configs, ckpt, digest):
        """Report default mirror and tile settings and the compatible cascade merge plan."""
        from det3d.inference.mirror_tta import inference_tta
        from det3d.inference.patch import saved_tile_settings

        if not issubclass(cls.PatchInfererCls, RetinaUNetInferer):
            source = "postprocess" if "postprocess" in configs else "plan_train"
            lines = [f"{stage}.tta: 0 (default; checkpoint {inference_tta(configs)})"]
            lines += [f"{stage}.tile_{key}: {value} (saved: {source})" for key, value in saved_tile_settings(configs).items()]
            return lines, []
        axes = cls.PatchInfererCls.default_mirror_axes
        tile = cls.PatchInfererCls.model_manager.inference_tile_settings()
        lines = [f"{stage}.tta: {2 ** len(axes)} (default; mirror_axes {axes})"]
        lines += [f"{stage}.tile_{key}: {value} (nnDetection default)" for key, value in tile.items()]
        merge, record = RetinaUNetNNDetInferer.matching_merge_plan(ckpt, "cascade", tile, digest)
        if record is None:
            lines.append(f"{stage}.merge: {merge.name} missing or stale (the cascade fits it on the first run)")
            return lines, []
        lines.append(f"{stage}.merge: {merge.name} {record['parameters']} (auto)")
        return lines, [merge]
    write_seg = False

    def __init__(
        self,
        run_w,
        run_p,
        localiser_labels,
        output=None,  # final predictions folder (None: project predictions_folder / run_p); stages under output/_stages/<stage>
        project_title=None,
        devices=(0,),
        safe_mode=False,
        patch_overlap=None,
        profile=None,
        save=True,
        save_localiser=True,
        debug=False,
        mirror_axes=None,
        save_views=False,
        use_nn_inference=None,
    ):
        """Retina U-Net merges boxes with nnDetection's ensembler and the checkpoint's cascade merge plan, which
        `run` fits on the validation fold's localiser crops when it is missing or stale. use_nn_inference=None
        takes the checkpoint's plan_train.use_nn_inference (absent: True); False keeps det3d's plain tile merge.
        Mirror axes are independent. Empty axes use the original view."""
        self.use_nn_inference = use_nn_inference
        super().__init__(
            run_w,
            run_p,
            localiser_labels,
            output,
            project_title=project_title,
            devices=devices,
            safe_mode=safe_mode,
            patch_overlap=patch_overlap,
            profile=profile,
            save_channels=False,
            save=save,
            save_localiser=save_localiser,
            debug=debug,
            merge_touching_labels=None,
            mirror_axes=mirror_axes,
            save_views=save_views,
        )
        self.output_writer = SaveDetOutputd(
            output_dir=self.output_folder, run_w=self.run_w, run_p=self.run_p,
            write_seg=self.write_seg, view_names=self.P.view_names(),
        )

    def markup_paths(self, image):
        """The two merged markup files written for this input image."""
        _, _, roi_path = det_output_paths(self.output_folder, image)
        return markup_paths(roi_path)

    def segmentation_names(self):
        """Retina U-Net segments the union of its detection classes as one foreground value."""
        if self.write_seg:
            return (self.params["configs"]["model_params"].get("class_name"),)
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
        supports_nn_merge = issubclass(self.PatchInfererCls, RetinaUNetInferer)
        axes = self.mirror_axes
        if supports_nn_merge and axes is None:
            axes = self.PatchInfererCls.default_mirror_axes
        if self.use_nn_inference is None:
            self.use_nn_inference = False

        settings = dict(
            run_name=self.run_p,
            ckpt=ckpt,
            output=helpers.stage_folder(self.output, self.run_p),
            project_title=self.project_title,
            devices=self.devices,
            patch_overlap=self.patch_overlap,
            safe_mode=self.safe_mode,
            params=self.params,
            debug=self.debug,
            save=False,
            save_views=self.save_views,
        )
        if not self.use_nn_inference:
            return self.PatchInfererCls(**settings, mirror_axes=axes)
        if not supports_nn_merge:
            raise ValueError("Fitted nnDetection box merging requires Retina U-Net")
        return RetinaUNetNNDetInferer(
            **settings,
            fit_merge_plan=False,
            merge_mode="cascade",
            mirror_axes=axes or None,
            mirror_views=None if axes else 1,
        )

    def run(self, data: list, chunksize=12, overwrite=False, localiser_overwrite=False):
        if self.use_nn_inference:
            P = self.P
            tile = P.model_manager.inference_tile_settings() | P.tile_overrides
            _, record = P.matching_merge_plan(P.source_checkpoint, "cascade", tile, P.checkpoint_sha256)
            if record is None:
                self.fit_merge_plan(chunksize)
        return super().run(data, chunksize=chunksize, overwrite=overwrite, localiser_overwrite=localiser_overwrite)

    def fit_merge_plan(self, chunksize=12, case_ids=None):
        """Sweep nnDetection's merge parameters on this cascade's own crops of the checkpoint's validation fold and
        write `<ckpt stem>_cascade.json`. Predicted cases are kept in the stage folder, so a stopped fit resumes.
        case_ids restricts the cohort."""
        P = self.P
        P.setup()
        stage, cases, label_map = P.open_merge_stage("cascade")
        if case_ids is not None:
            cases = {case_id: cases[case_id] for case_id in case_ids}
        self.collect_crop_states(cases, stage, label_map, chunksize)
        P.setup()
        record = P.sweep(list(cases), stage / "states", stage / "gt", label_map, "cascade", DUSTING_THRESHOLD_MM)
        shutil.rmtree(stage)
        self.cuda_clear()
        return record

    def collect_crop_states(self, cases, stage, label_map, chunksize=12):
        """Predict the localiser crop of each case into `stage/states` and write its references to `stage/gt` in
        the crop's model grid. A case with both files is skipped."""
        import nndet.compat  # noqa: F401
        from nndet.inference.ensembler.detection import BoxEnsemblerSelective

        P = self.P
        states, gt = stage / "states", stage / "gt"
        states.mkdir(exist_ok=True)
        done = set(BoxEnsemblerSelective.get_case_ids(states))
        todo = [case_id for case_id in cases
                if case_id not in done or not (gt / f"{case_id}_boxes_gt.npz").is_file()]
        P.save_states = states
        try:
            for sublist in chunks(todo, n_sized_chunks=chunksize):
                images = [cases[case_id]["image"] for case_id in sublist]
                bboxes = self.extract_fg_bboxes(self.load_images(images), overwrite=False)
                self.patch_prediction(self.apply_bboxes(self.load_images(images), bboxes))
                self.cuda_clear()
                for case_id, bbox in zip(sublist, bboxes):
                    # The crop keeps the full image's affine, so the saved grids are relative to the crop start.
                    start = [axis.start for axis in bbox[-3:]] * 2
                    records = json.loads((stage / "references" / f"{case_id}.json").read_text())["boxes"]
                    records = [dict(record, bbox_xyzxyz=[v - o for v, o in zip(record["bbox_xyzxyz"], start)])
                               for record in records]
                    properties = BoxEnsemblerSelective.from_checkpoint(states, case_id).properties
                    P.write_ground_truth(case_id, records, properties, label_map, gt)
        finally:
            P.save_states = None

    def decollate_case(self, batch):
        return {"image": decollate_image(batch["image"], batch["image"])}

    def decollate_patches(self, pa, bboxes, full_metas=None):
        output = []
        for case_idx, batch in enumerate(pa[self.P.run_name]):
            item = {
                **self.decollate_case(batch),
                "pred_box": batch["pred_box"].detach().cpu(),
                "pred_label": batch["pred_label"].detach().cpu(),
                "pred_score": batch["pred_score"].detach().cpu(),
                "bounding_box": bboxes[case_idx],
                "source_image": batch["source_image"],
                "crop_spatial_shape": batch["crop_spatial_shape"],
                **{key: batch[key].detach().cpu() for key in self.P.box_keys()[1:]},
                **{key.replace("box", k): batch[key.replace("box", k)].detach().cpu()
                   for key in self.P.box_keys()[1:] for k in ("label", "score")},
            }
            if full_metas is not None:
                item["full_meta"] = full_metas[case_idx]
            output.append(item)
        return output

    def patch_prediction(self, data):
        sources = helpers.image_paths_from_data(data)
        crop_shapes = [tuple(int(v) for v in dat["image"].shape[-3:]) for dat in data]
        preds = super().patch_prediction(data)
        for i, batch in enumerate(preds[self.P.run_name]):
            batch["source_image"] = sources[i]
            batch["crop_spatial_shape"] = crop_shapes[i]
        return preds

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

    def setup_patch_inferer(self):
        if self.use_nn_inference is None:
            plan = self.params["configs"]["plan_train"]
            self.use_nn_inference = plan.get("use_nn_inference", True)
        return super().setup_patch_inferer()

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


    plan_path, plan = patch.matching_merge_plan(
        patch.source_checkpoint, "cascade", tile_settings, patch.checkpoint_sha256
    )
    if plan is None:
        raise RuntimeError(f"No matching fitted cascade plan at {plan_path}")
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

