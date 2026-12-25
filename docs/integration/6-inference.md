# Phase 6: inference, fusion and parameter sweep

Index: [../nndetection-integration.md](../nndetection-integration.md).

Path prefixes: `N/` = `/home/ub/code/nnDetection/`, `F/` = `/home/ub/code/fran/fran/`, `D/` = `/home/ub/code/det3d/det3d/`.

A "prediction set" below is all boxes from one model under one mirroring variant, over all tiles of a case.

```mermaid
flowchart TB
  subgraph NN["nnDetection"]
    direction TB
    n1["Preprocess case as in training<br/>N/nndet/preprocessing/preprocessor.py<br/>GenericPreprocessor.preprocess_test_case"]
    n2["Tile at 50 percent overlap<br/>N/nndet/inference/predictor.py<br/>Predictor.tile_case"]
    n3["For each model and each of 8 mirrors<br/>N/nndet/inference/predictor.py<br/>Predictor.predict_tiles"]
    n4["Per-patch decode, NMS 0.6, keep 100<br/>N/nndet/core/retina.py<br/>BaseRetinaNet.postprocess_detections_single_image"]
    n5["Mirror boxes back<br/>N/nndet/io/transforms/spatial.py<br/>Mirror"]
    n6["Tile-position weight, shift to case<br/>N/nndet/inference/ensembler/detection.py<br/>BoxEnsemblerSelective.process_batch"]
    n7["Per set: top 1000, weighted NMS 0.1<br/>N/nndet/inference/ensembler/detection.py<br/>BoxEnsemblerSelective.process_model"]
    n8["Across sets: Weighted Box Clustering 0.5<br/>N/nndet/inference/detection/wbc.py<br/>batched_wbc"]
    n9["Restore to original grid, save<br/>N/nndet/inference/restore.py<br/>restore_detection"]
    n10["Sweep five parameters on validation<br/>N/nndet/inference/sweeper.py<br/>BoxSweeper.run_postprocessing_sweep"]
    n11["Collect fold checkpoints, pooled sweep<br/>N/scripts/consolidate.py<br/>main"]
    n1 --> n2 --> n3 --> n4 --> n5 --> n6 --> n7 --> n8 --> n9
    n10 -. "chosen values" .-> n7
    n10 -. "chosen values" .-> n8
    n11 -. "all fold models" .-> n3
  end
  subgraph DT["det3d"]
    direction TB
    d1["Retina U-Net CLI<br/>D/run/inference/infer_cascade.py<br/>main"]
    d2["Localiser crop<br/>D/inference/cascade.py<br/>DetSegBBoxCascadeInferer"]
    d3["Spacing, RAS, clip and rescale<br/>D/inference/patch.py<br/>create_preprocess_transforms"]
    d4["Sliding window, eight views by default<br/>D/inference/patch.py<br/>RetinaUNetInferer.predict_inner"]
    d5["Per-tile decode, NMS 0.6, keep up to 100<br/>N/nndet/core/retina.py<br/>BaseRetinaNet.postprocess_detections_single_image"]
    d6["Merge tiles within each view, then cluster across views<br/>D/inference/patch.py<br/>make_tta_ensembler, merge_tta_views"]
    d7["Invert spacing, orientation, crop offset<br/>D/inference/post.py<br/>InvPreprocessBoxd, Offd, BoxRd"]
    d8["Save boxes in voxel and world coordinates<br/>D/utils/bbox_sidecar.py<br/>save_inference_sidecar"]
    d1 --> d2 --> d3 --> d4 --> d5 --> d6 --> d7 --> d8
  end
```

## 6.1 Tiling

**nnDetection.** Every case is cut into patches of the training size with 50% overlap on each axis. The grid is placed symmetrically, so the first and last patches overhang the case equally, and overhanging patches are shifted back inside.

**Rationale.** "Due to limited GPU memory, nnDetection uses sliding window inference with overlapping patches" (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, Empirical Parameters). Retina U-Net states that tiling is designed "to avoid potential artifacts that arise due to effects at the patch boundaries (e.g. by allowing for sufficient overlap between patches)" (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Sec. 3.2). nnU-Net spaces adjacent predictions by half a patch "to prevent stitching artifacts" (Isensee 2020, [Automated design of deep learning methods](https://arxiv.org/abs/1904.08128), Supplementary Information B). No stated rationale found for the symmetric grid placement.

**det3d today.** Retina U-Net uses MONAI's sliding-window grid with the checkpoint overlap or an explicit override. The default eight-view path uses it even when the crop fits in one patch.

**Home.** `RetinaUNetInferer.predict_inner` in `D/inference/patch.py`, on top of `BaseInferer` in `F/inference/base.py`.

**Issues in det3d code.** B9, E2 in [issues.md](issues.md).

## 6.2 Test-time mirroring

**nnDetection.** Each patch is predicted eight times: unchanged and mirrored along every combination of the three axes. Predicted boxes are mirrored back before anything else happens. Each variant stays a separate prediction set. On by default.

**Rationale.** nnDetection clusters "predictions from multiple models or different test time augmentations" with Weighted Box Clustering (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, Empirical Parameters). Retina U-Net ensembles over test-time mirroring and several models "to compensate for unstable statistics on small data sets" (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Sec. 4.2); nnU-Net applies "test time augmentation by mirroring along all axes" without a stated reason (Isensee 2020, [Automated design of deep learning methods](https://arxiv.org/abs/1904.08128), Methods, Inference). No ablation of mirroring alone was found.

**det3d today.** Retina U-Net prediction and merge-plan fitting default to the same eight views. Pass `mirror_axes=()` for identity only.

**Home.** `D/inference/mirror_tta.py`, called from `RetinaUNetInferer.predict_inner`.

## 6.3 Per-patch filtering

**nnDetection.** Each tile pools candidates across levels, keeps up to 10,000, requires score > 0 and every side ≥ 0.01 voxel, then applies class-wise NMS at IoU 0.6 and keeps up to 100 boxes.

**Rationale.** No stated rationale found in the nnDetection paper, its supplement or repository.

**det3d today.** Retina U-Net inference and merge-plan fitting use these defaults and the upstream tile filter for both new and existing checkpoints.

**Home.** `RetinaUNetManager.inference_tile_settings` in `D/managers/retinaunet.py`.

## 6.4 Merging tiles within one set

**nnDetection.** Each box gets a weight from where it sits in its tile: 1 in the central half, falling linearly to 0.5 at the corner, computed in tile coordinates. Boxes are then moved to case coordinates. Per set: keep the top 1,000, clip to the case, drop tiny boxes, run class-wise NMS at IoU 0.1 ranked by score × weight, keep 100.

**Rationale.** nnDetection clusters overlaps across neighbouring patches by NMS "while weighing predictions near the center of a patch higher than predictions at the border" (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, Empirical Parameters). The weight comes from Retina U-Net's patch-centre factor, which "down-weights boxes based on the distance to the input patch center, where most image context is captured" (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Sec. 3.2). nnU-Net gives the same reason for voxel weights: "the accuracy of segmentation decreases towards the borders of the window" (Isensee 2020, [Automated design of deep learning methods](https://arxiv.org/abs/1904.08128), Methods, Inference). No stated rationale found for the tile NMS IoU of 0.1 or the 1,000 and 100 box limits.

**det3d today.** The ensembler weights boxes in tile coordinates before shifting them, then uses nnDetection's per-view merge and 100-box limit. A matching plan supplies fitted thresholds.

**Home.** `swi_predictor`, `box_tile_weight`, `merge_tile_boxes` in `D/inference/patch.py`.

## 6.5 Fusion across sets

**nnDetection.** All sets are pooled and fused by Weighted Box Clustering. Starting from the highest-scoring box, every box overlapping it by more than IoU 0.5 joins its cluster. The cluster becomes one box whose coordinates are the score-weighted average and whose score is the weighted mean score, reduced in proportion to the number of sets that did not contribute a box. A lesion found by 3 of 40 sets therefore scores far lower than one found by all 40.

**Rationale.** Weighted Box Clustering was proposed because predictions from tiling, test-time augmentation and ensembling need consolidating, and the prior knowledge about the expected number of predictions at a position "is used to down-weight" the score for views that "did not contribute at least one box to the cluster" (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Sec. 3.2); nnDetection adopts it (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, Empirical Parameters). In one 2D lung-CT example with 100 box predictions from 4 mirror settings and 5 epochs, WBC left one false positive, whereas NMS left several with scores as high as 83% (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Fig. 4). No other ablation of WBC against NMS was found.

**det3d today.** One nnDetection ensembler collects a slot `model{m}_t{t}` for each fold and mirror view. It fuses all slots once with Weighted Box Clustering and keeps all surviving clusters. Segmentation probabilities are averaged across views and folds. By default, one foreground label uses `batched_wbc_ensemble`. Multiple foreground labels use `wbc_nms_no_label_ensemble`, which clusters within each class, then suppresses overlapping boxes regardless of class. The surviving box keeps its own score and label. Fitted plans use the recorded merge function.

**Home.** `RetinaUNetNNDetInferer.merge_tta_views` in `D/inference/patch.py`.

## 6.6 Parameter sweep

**nnDetection.** After training, the fold's validation cases are predicted in full (final checkpoint, eight mirrors) and the raw per-set boxes are saved. Five ensembler parameters are then tuned one at a time, each on a small grid, keeping the best before moving to the next: per-set NMS IoU, per-set NMS function (with or without position weights), fusion IoU, minimum score, minimum box size. The target is mean AP over IoU 0.10–0.50. The chosen values are saved with the plan (`plan_inference.pkl`) and read at test time.

**Rationale.** nnDetection states that "parameters which are only required during the inference procedure are empirically optimized by evaluating the performance on the validation set" (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Fig. 1), and that "due to their interdependencies" it starts from a pre-defined initialisation and optimises them sequentially (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, Empirical Parameters). The raw per-set predictions are saved "to avoid multiple model prediction runs during the parameter sweeps" (nnDetection repository, [README](https://github.com/MIC-DKFZ/nnDetection/blob/main/README.md), Inference). No stated rationale found for the mean-AP target over IoU 0.10 to 0.50 or for the grids.

**Explicit fitting.** Call `detector.fit_merge_plan()` on a fresh `RetinaUNetNNDetInferer` for whole scans. For localiser crops call `cascade.fit_merge_plan()` on a `DetSegBBoxCascadeInferer` with nnDetection enabled. FRAN selects the cascade plan through `prepare_for_cascade()`. The cascade supplies the cropped images and bounding boxes. The detector subtracts the crop origin from both reference corners before converting them to model-grid coordinates.

Both calls accept `case_ids` to restrict the validation fold. They retain negative cases, apply the 1 mm reference dust filter and resume cases with both a saved prediction and reference. The detector verifies the exact cohort before scoring and removes the stage only after writing the plan.

After training, det3d reads `plan_train.mode` from the checkpoint and fits on the validation fold in the same input format used for training. Mode `lbd` uses the stored crops and their already remapped label maps to write `<ckpt stem>_cascade.json`. Mode `source` uses full CTs and remaps their dataset label maps to write `<ckpt stem>_whole-scan.json`. Both modes keep the checkpoint's `fg_labels` and apply the 1 mm dust rule to the references. The fit reuses a plan that matches the artifact mode, checkpoint SHA-256 and tile settings.

Starting from the current inference settings, `BoxSweeper` replays the saved predictions for each candidate below. It keeps the value with the highest validation mean average precision before trying the next row. The metric is `mAP_IoU_0.10_0.50_0.05_MaxDet_100`. A stricter score or size cutoff can remove false positives, but losing real lesions can lower average precision.

| Order | Parameter | Candidates and effect |
|---|---|---|
| 1 | `model_iou` | 0.00001, 0.1, 0.2, 0.3, 0.4, 0.5. Controls how much same-class boxes may overlap before one suppresses another within a view. |
| 2 | `model_nms_fn` | Position-weighted or ordinary non-maximum suppression. Determines how competing boxes are ranked within a view. |
| 3 | `ensemble_iou` | Same candidates as `model_iou`. Controls which boxes from different views are clustered into one detection. |
| 4 | `model_score_thresh` | 0.0 through 0.6 in steps of 0.1. Only candidates scoring strictly above the cutoff enter the within-view merge. |
| 5 | `remove_small_boxes` | 0.01, 2, 3, 4, 5, 6 or 7 voxels. Drops a clipped candidate if any side is shorter than the cutoff. |

**Saved settings.** det3d writes `<run>/checkpoints/inference_plans/<ckpt stem>_cascade.json` with the chosen parameters, metric and score, validation case IDs, checkpoint SHA-256 and tile settings. Whole-scan inference has its own `_whole-scan.json` plan. The detector checks the plan mode, checkpoint SHA-256, tile settings and merge parameters before loading the network. A missing, stale or invalid plan stops inference with its absolute path and the explicit fit call. Changing only mirror axes reuses the plan. The settings report checks the same file without fitting or loading the network.

**Primary papers.** Baumgartner et al. describe sequential validation-based selection in *nnDetection: A Self-configuring Method for Medical Object Detection* (MICCAI 2021, §2). Jaeger et al. introduce Weighted Box Clustering in *Retina U-Net: Embarrassingly Simple Exploitation of Segmentation Supervision for Medical Object Detection* (2020, §3.2). The exact candidate values above come from `BoxEnsemblerSelective.sweep_parameters` in the local nnDetection implementation. [nnDetection](https://arxiv.org/abs/2106.00817) · [Retina U-Net](https://arxiv.org/abs/1811.08661)

**Implementation.** [RetinaUNetNNDetInferer](../../det3d/inference/patch.py) owns `fit_merge_plan`, `merge_plan_stage` and `read_merge_plan`.

## 6.7 Fold ensemble

**nnDetection.** Consolidation copies each fold's final checkpoint into one folder and, optionally, repeats the sweep on the pooled out-of-fold predictions. Test prediction loads all checkpoints: 5 models × 8 mirrors = 40 sets into one fusion (6.5). For LUNA16, which has no separate test set, each case is predicted only by its own fold's model.

**Rationale.** nnDetection ensembles the five cross-validation models for the final prediction and gives no reason of its own (Baumgartner 2021, [nnDetection](https://arxiv.org/abs/2106.00817), Sec. 2, nnDetection application). nnU-Net states that the five models serve as an ensemble "to further increase the robustness of our models" (Isensee 2018, [nnU-Net](https://arxiv.org/abs/1809.10486), Sec. 2.4), and Retina U-Net states that "ensembling over multiple selected epochs is able to reduce noise effects" in validation-based model selection (Jaeger 2020, [Retina U-Net](https://arxiv.org/abs/1811.08661), Sec. 3.2). For LUNA16, each case is predicted by its own fold's model because the challenge protocol uses each subset as the test set of one fold (Setio 2017, [LUNA16](https://arxiv.org/abs/1612.08012), Sec. 3.2).

**det3d today.** Pass one run or comma-separated folds to `--run-p`. Each run uses its pinned checkpoint or `last.ckpt`, with an explicit snapshot selected by `RUN@CKPTSTEM`. Retina U-Net loads one state dictionary per fold into the same network. Each validation scan contributes only its held-out fold's mirror slots to a single pooled sweep per mode.

Single runs keep `<stem>_<mode>.json`. Fold plans use `ensemble_<digest12>_<mode>.json` beside the alphabetically first run in `inference_plans/`. The digest is SHA-256 of the concatenated sorted checkpoint SHA-256 strings. Each plan records those hashes and applies to either `cascade` or `whole-scan`.

**Home.** `RetinaUNetNNDetInferer.run_swi` and `fit_merge_plan` in `D/inference/patch.py`, with `validation_cases` and `merge_plan_identity` in `D/inference/merge_plan.py`.

## 6.8 Restore to image space

**nnDetection.** Boxes are permuted back to the original axis order, scaled by the spacing ratio and shifted by the crop offset. Output is a pickle per case with boxes, scores and labels in original voxel coordinates.

**Rationale.** No stated rationale found in the nnDetection paper, its supplement or repository.

**det3d today.** `InvPreprocessBoxd` inverts spacing and orientation on the eight corners, `Offd` adds the localiser crop offset, `BoxRd` restores the original orientation, and `SaveDetOutputd` adds world coordinates. Output is a JSON sidecar and a Slicer markup file per case.

**Home.** Exists (`D/inference/post.py`).

**Issues in det3d code.** C6 in [issues.md](issues.md).

