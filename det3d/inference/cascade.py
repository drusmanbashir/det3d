import json
from copy import deepcopy
from pathlib import Path
from det3d.inference.patch import DetPatchRetinaNet, DetPatchRetinaUNet
from det3d.inference.post import BoxRd, Offd, SaveDetOutputd, det_output_paths
from fran.inference import helpers
from fran.inference.cascade import CascadeInferer as FranCascadeInferer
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

    PatchInfererCls = DetPatchRetinaNet
    build_kwargs = ("run_w", "run_p", "localiser_labels", "output", "save_localiser", "safe_mode", "devices", "save",
                    "project_title")
    keys_postproc = "SqL,Off,BoxR,Sav"
    keys_postproc_safe = keys_postproc  # boxes only: safe mode changes nothing

    @classmethod
    def settings_lines(cls, stage, configs, ckpt, digest):
        """fran resolved_settings hook: mirror TTA, tile box filter (`saved_tile_settings`, older runs from `plan_train`)
        and the whole-scan merge plan; the merge plan is the extra file."""
        from det3d.inference.mirror_tta import inference_tta
        from det3d.inference.patch import saved_tile_settings

        source = "postprocess" if "postprocess" in configs else "plan_train"
        lines = [f"{stage}.tta: 0 (default; checkpoint {inference_tta(configs)})"]
        lines += [f"{stage}.tile_{key}: {value} (saved: {source})" for key, value in saved_tile_settings(configs).items()]
        merge = ckpt.parent / "inference_plans" / f"{ckpt.stem}_whole-scan.json"
        if not merge.is_file() or json.loads(merge.read_text())["checkpoint_sha256"] != digest:
            lines.append(f"{stage}.merge: {merge.name} missing or stale (the det3d merge-plan stage writes it at setup)")
            return lines, []
        lines.append(f"{stage}.merge: {merge.name} {json.loads(merge.read_text())['parameters']} (saved)")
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
    ):
        """None or empty mirror_axes runs the original view only. save_views keeps every
        mirror view: seg class scores under TTA_VIEWS_KEY and per-view box sidecars."""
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
        return self.PatchInfererCls(
            run_name=self.run_p,
            output=helpers.stage_folder(self.output, self.run_p),
            project_title=self.project_title,
            devices=self.devices,
            patch_overlap=self.patch_overlap,
            safe_mode=self.safe_mode,
            params=self.params,
            debug=self.debug,
            save=False,
            mirror_axes=self.mirror_axes,
            save_views=self.save_views,
        )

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
            "Sav": SaveDetOutputd(
                output_dir=self.output_folder,
                run_w=self.run_w,
                run_p=self.run_p,
                write_seg=self.write_seg,
                view_names=self.P.view_names(),
            ),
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

    PatchInfererCls = DetPatchRetinaUNet
    keys_postproc = "SqL,MR,Int,W,F,R,Off,BoxR,Sav"
    keys_postproc_safe = "SqL,MR,W,F,R,Off,BoxR,Sav"
    write_seg = True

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
    from pathlib import Path

    import SimpleITK as sitk
    import torch
    from fran.inference import helpers
    from fran.inference.cascade import img_bbox_collated
    from fran.inference.common_vars import *
    from label_analysis.geometry_pt import LabelMapGeometryPT
    from utilz.helpers import pp
    from utilz.imageviewers import ImageBBoxViewer, ImageMaskViewer

    from det3d.inference.visualize import sidecar_pred_boxes

    from fran.configs.best_runs import BEST_RUNS, run_names

    devices = [0]
    safe_mode = True
    patch_overlap = 0.5
    overwrite = True
    debug_ = False
    chunksize = 1

    def default_run_w():
        return run_names(BEST_RUNS["totalseg"]["whole"])[0]


# %%
# %%
#SECTION:-------------------- setup--------------------------------------------------------------------------------------
# SECTION:-------------------- LIDC cascade — 0 config -------------------------------------------------------------------
    run_p = "LIDC-PANGS"
    localiser = helpers.resolve_localiser("lung", "NVSEG-CT")  # NVSEG lung IDs from label_analysis.anatomy
    run_w = localiser.run
    localiser_labels = localiser.labels
    project_title = "lidc"

    lidc_lm = Path("/media/UB/datasets/lidc/lms")  # section 6 only; litq below has no GT
    litq_fldr = Path("/s/xnat_shadow/litq/images_unsegmented")  # no lms in xnat_shadow for these
    imgs = sorted(litq_fldr.glob("*CAP*.nii.gz"))[:5]  # CAP scans: chest in field for the lung localiser
    case_id = imgs[0].name.replace(".nii.gz", "")
    # output = Path("/s/agent_rw/tmp/runs") / f"{run_w}_{run_p}_litq"
    print(run_w, localiser_labels, [p.name for p in imgs])


# %%
# SECTION:-------------------- LIDC cascade — 1 inferer -----------------------------------------------------------------

    En = DetSegBBoxCascadeInferer(
        run_w=run_w,
        run_p=run_p,
        # output=output,
        project_title=project_title,
        devices=devices,
        localiser_labels=localiser_labels,
        safe_mode=safe_mode,
        patch_overlap=patch_overlap,
        save=True,
        save_localiser=False,
        debug=debug_,
    )
    print("patch postproc", En.P.keys_postproc)
    En.create_and_set_postprocess_transforms()
    print("cascade postproc", En.postprocess_tfms_keys)  # safe_mode chain, not keys_postproc

# %%
    preds = En.run(imgs, chunksize=chunksize, overwrite=overwrite)  # final seg path per case (BaseInferer.run)

# %%
    sidecar = json.loads(Path(det_output_paths(En.output_folder, imgs[0])[1]).read_text())
    img = sitk.GetArrayFromImage(sitk.ReadImage(str(imgs[0]))).transpose(2, 1, 0)
    img_pt = torch.from_numpy(img)
    pred_pt = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(preds[0]))).transpose(2, 1, 0))
    boxes_pt = torch.from_numpy(sidecar_pred_boxes(sidecar))
# %%
    ImageMaskBboxViewer(img_pt, pred_pt, boxes_pt)
# %%
# SECTION:-------------------- LIDC cascade — 2 localiser bboxes --------------------------------------------------------
    imgs_sublist = imgs[:1]
    En.create_and_set_postprocess_transforms()
    data = En.load_images(imgs_sublist)
    image_paths = helpers.image_paths_from_data(data)
    En.bboxes = En.extract_fg_bboxes(
        data,
        overwrite=En.localiser_overwrite,
    )
    pp(En.bboxes[0])
    data = En.load_images(image_paths)
    data = En.apply_bboxes(data, En.bboxes)

    full_metas = [dat["full_meta"] for dat in data]
    pred_patches = En.patch_prediction(data)
    pred_patches = En.decollate_patches(pred_patches, En.bboxes, full_metas)
    pred_patches[0].keys()
    pred = pred_patches[0][run_p]  # DetSegBBoxCascadeInferer.decollate_case keys the seg by run_p
    bbo = pred_patches[0]["pred_box"]
    scores = pred_patches[0]["pred_score"]
    _,idx = torch.sort(scores, descending=True)
    bbo_sorted = bbo[idx]
    bbo2 = bbo_sorted[:50]
    
    img = data[0]["image"].detach().cpu()
    ImageMaskBboxViewer(img, pred[0], bbo2)
    torch.save(pred_patches[0], output / f"{case_id}_pred_patches.pt")


    
# %%

    dici = pred_patches[0]
# %%
    En.keys_postproc
    'SqL,MR,W,F,R,Off,BoxR,S'
    tfms = En.postprocess_transforms_dict
# %%
    S = tfms["SqL"]
    dici = S(dici)

    M = tfms["MR"]
    dici = M(dici)

    W = tfms["W"]
    dici = W(dici)
    dici["pred"].shape

    F = tfms["F"]
    dici = F(dici)
    dici['pred'].shape
    b1 = dici["bounding_box"]
    bbo = dici["pred_box"][0]

    R = tfms["R"]
    dici = R(dici)

    O = tfms["Off"]
    dici = O(dici)

    B = tfms["BoxR"]
    dici = B(dici)
    bbo2 = dici["pred_box"][0]
    ImageMaskBboxViewer(dici["pred"][0], dici["pred"][0], bbo2)
    pred = dici["pred"][0]

    S2 = tfms["Sav"]
    dici = S2(dici)
# %%
# %%
#SECTION:-------------------- postprocess end --------------------------------------------------------------------------------------  # T:block_meta_end|CascadeInferer.postprocess
    # end PythonMethodScratch  # T:block_end|CascadeInferer.postprocess
# %%
# SECTION:-------------------- LIDC cascade — 3 crop + patch (patch post only) -------------------------------------------
    image_paths = helpers.image_paths_from_data(data)
    data = En.load_images(image_paths)
    data = En.apply_bboxes(data, En.bboxes)
    full_metas = [dat["full_meta"] for dat in data]
    print("crop shape", tuple(data[0]["image"].shape))
    data[0]["image"]
    data[0].keys()
    img = data[0]["image"].detach().cpu()
    # ImageMaskViewer([img,img],'im') # works

# %%
    En.P.setup()
    En.P.prepare_data(data=data, collate_fn=img_bbox_collated)
    En.P.create_and_set_postprocess_transforms()

# %%
    batch = next(iter(En.P.predict()))
# %%
    print("pre-postprocess keys", sorted(batch.keys()))
    img = batch["image"]
    img.shape
    batch.keys()
    batch.keys()
    bbo = batch["merged_boxes"]
    scores = batch["merged_scores"]
    pred = batch["stitched_seg"]
    bbo2 = bbo[0]
    lm  =pred[0,1]
    im = img[0,0]
    # ImageMaskViewer([im, lm],'im')
    ImageBBoxViewer(im,bbo2)
# %%
    dici0 = batch
    img = dici0["image"]
    pred = dici0["stitched_seg"]
    dici0.keys()
    torch.save(dici0, "/s/agent_rw/tmp/lidc_020.pt")

# %%

    # img2 = img[0,0]
    # img2.shape
    # ImageBBoxViewer(img2,bbo2) #HACK: perfect bbox and pred

    batch2 = En.P.postprocess(batch)
    batch2['image'].shape
    batch2['pred'].shape
    batch2['pred_box'][0]

    pred = batch2['pred'][0]
    bbo2 = batch2['pred_box'][0]
    ImageMaskBboxViewer(pred, pred, bbo2)
    # end PythonMethodScratch  # T:block_end|PackRetinaUNetPredsd.__call__
# %%
# SECTION:-------------------- LIDC cascade — 4 decollate + cascade post stepwise --------------------------------------
    pred_patches = En.patch_prediction(data)
    decollated = En.decollate_patches(pred_patches, En.bboxes, full_metas)
    dici = decollated[0]
    print("decollated keys", sorted(dici.keys()))
    dici["pred_box"][0]
    dici[run_p].shape  # seg keyed by run_p until MR merges it into "pred"

# %%
    En.create_and_set_postprocess_transforms()
    tfms = En.postprocess_transforms_dict
    keys = En.postprocess_tfms_keys.split(",")  # the chain En.run applies (safe_mode drops Int)
    for key in keys:
        if key == "Sav":
            continue
        dici = tfms[key](dici)
        fg = int(dici["pred"].sum()) if "pred" in dici else None
        nbox = dici["pred_box"].shape[0] if "pred_box" in dici else None
        print(key, "pred fg", fg, "n_boxes", nbox)

# %%
# SECTION:-------------------- LIDC cascade — 5 viz full volume ----------------------------------------------------------
    src = helpers.load_images_nifti(imgs)[0]["image"].detach().cpu()
    pred_full = dici["pred"][0].detach().cpu()
    boxes_full = dici["pred_box"].detach().cpu()
    src.shape
    pred_full.shape
    ImageMaskViewer([src, pred_full], "im")
    ImageBBoxViewer(src, boxes_full)

# %%
# SECTION:-------------------- LIDC cascade — 6 CC vs GT ----------------------------------------------------------------
# LIDC images only: needs lidc_lm/<case_id>; the litq images_unsegmented set has no GT.
    gt_fn = lidc_lm / f"{case_id}.nii.gz"
    gt_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_fn)))
    gt_t = torch.from_numpy(gt_arr).permute(2, 1, 0).contiguous()
    pred_t = pred_full.squeeze(0)
    L_gt = LabelMapGeometryPT(li=gt_t, ignore_labels=[0], compute_feret=False)
    L_pr = LabelMapGeometryPT(li=pred_t, ignore_labels=[0], compute_feret=False)
    if len(L_gt.nbrhoods) and len(L_pr.nbrhoods):
        cc_gt = L_gt.nbrhoods.iloc[0][["centroid_x", "centroid_y", "centroid_z"]].astype(float)
        cc_pr = L_pr.nbrhoods.iloc[0][["centroid_x", "centroid_y", "centroid_z"]].astype(float)
        dist = float(((cc_gt - cc_pr) ** 2).sum() ** 0.5)
        print("CC dist voxels", dist, "gt", cc_gt.tolist(), "pred", cc_pr.tolist())
    else:
        print("CC skip: gt nbrhoods", len(L_gt.nbrhoods), "pred nbrhoods", len(L_pr.nbrhoods))

# %%
# SECTION:-------------------- LIDC cascade — 7 full run (optional save) -----------------------------------------------
    En.save = True
    preds = En.run(imgs, chunksize=chunksize, overwrite=overwrite)
    for img_fn, seg_fn in zip(imgs, preds):
        sidecar = json.loads(Path(det_output_paths(En.output_folder, img_fn)[1]).read_text())
        seg = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_fn)))
        print(seg_fn.name, "pred fg", int((seg > 0).sum()), "n_boxes", len(sidecar["predictions"]))
